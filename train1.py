import os
import json
import logging
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_recall_fscore_support,
)
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    CLIPModel,
    CLIPProcessor,
    get_cosine_schedule_with_warmup,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# CONFIG
class Config:
    # Root data directory.
    # Subfolders train/ dev/ test/ each contain images + their CSV.
    data_dir:       str = "chinees"

    # CSV filename inside each split folder (auto-detected if not found)
    train_csv:      str = "train.csv"
    dev_csv:        str = "dev.csv"
    test_csv:       str = "test.csv"

    output_dir:     str = "outputs"
    checkpoint_dir: str = "checkpoints/chinese_irish"

    # CSV column names
    col_image_id:   str = "image_id"
    col_text:       str = "transcriptions"
    col_label:      str = "irish_labels"

    # Models
    qwen_model:     str = "Qwen/Qwen3.5-2B"
    clip_model:     str = "openai/clip-vit-large-patch14"

    # Training
    epochs:         int   = 10
    batch_size:     int   = 16
    lr_muril:       float = 1e-5    # Qwen last-2-layers LR (lower = safer)
    lr_head:        float = 5e-5
    warmup_ratio:   float = 0.1
    weight_decay:   float = 0.01
    max_grad_norm:  float = 1.0
    fp16:           bool  = False   # Disabled: Qwen3.5-2B uses bfloat16, GradScaler not needed
    label_smoothing:float = 0.1
    max_text_len:   int   = 128     # increase to 256 if transcriptions are long

    # Architecture
    hidden_dim:     int   = 512
    num_heads:      int   = 8
    dropout:        float = 0.3

    seed:           int   = 42


CFG = Config()

# DATA UTILITIES
def load_split_csv(split_dir: str, preferred_name: str) -> pd.DataFrame:
    """
    Load the CSV for a split.
    Tries preferred_name first; falls back to any .csv found in the folder.
    """
    exact = os.path.join(split_dir, preferred_name)
    if os.path.exists(exact):
        return pd.read_csv(exact)
    csvs = sorted(Path(split_dir).glob("*.csv"))
    if csvs:
        logger.warning(f"'{preferred_name}' not found in {split_dir}; using '{csvs[0].name}'")
        return pd.read_csv(csvs[0])
    raise FileNotFoundError(f"No CSV file found in {split_dir}")



# DATASET
class MemeDataset(Dataset):
    """
    image_dir = split folder, e.g. data/train/
    Images are named <image_id>.jpg (or .jpeg / .png / .webp)
    and sit directly inside image_dir alongside the CSV.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: str,
        tokenizer,
        clip_processor: CLIPProcessor,
        cfg: Config,
        split: str = "train",
    ):
        if split != "test":
            df = df.dropna(subset=[cfg.col_label]).copy()
            # Use shared normalise_labels() so string/int labels both work
            df[cfg.col_label] = normalise_labels(df[cfg.col_label])

        self.df        = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.tokenizer = tokenizer
        self.clip_proc = clip_processor
        self.cfg       = cfg
        self.split     = split

    def __len__(self):
        return len(self.df)

    def _load_image(self, image_id: str) -> Image.Image:
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            p = self.image_dir / f"{image_id}{ext}"
            if p.exists():
                return Image.open(p).convert("RGB")
        return Image.new("RGB", (224, 224), (128, 128, 128))

    def __getitem__(self, idx: int) -> Dict:
        row      = self.df.iloc[idx]
        image_id = str(row[self.cfg.col_image_id])
        text     = str(row.get(self.cfg.col_text, "") or "")
        label    = int(row[self.cfg.col_label]) if self.split != "test" else -1

        image        = self._load_image(image_id)
        clip_out     = self.clip_proc(images=image, return_tensors="pt", padding=True)
        pixel_values = clip_out["pixel_values"].squeeze(0)

        enc = self.tokenizer(
            text,
            max_length=self.cfg.max_text_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "image_id":       image_id,
            "pixel_values":   pixel_values,
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(label, dtype=torch.long),
        }


def collate_fn(batch: List[Dict]) -> Dict:
    return {
        "image_id":       [b["image_id"] for b in batch],
        "pixel_values":   torch.stack([b["pixel_values"]   for b in batch]),
        "input_ids":      torch.stack([b["input_ids"]      for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "label":          torch.stack([b["label"]          for b in batch]),
    }


# Shared label normalisation used by both the dataset and the sampler
_LABEL_MAP = {
    "misogyny": 1, "misogynous": 1, "1": 1,
    "not-misogyny": 0, "not_misogyny": 0, "non-misogyny": 0,
    "not misogyny": 0, "0": 0,
}


def normalise_labels(series: pd.Series) -> np.ndarray:
    """Convert a label column that may contain strings or ints -> numpy int array."""
    try:
        return series.astype(int).values
    except (ValueError, TypeError):
        mapped = series.astype(str).str.strip().str.lower().map(_LABEL_MAP)
        if mapped.isna().any():
            unknown = series[mapped.isna()].unique().tolist()
            raise ValueError(
                f"Unrecognised label values: {unknown}. "
                "Add them to _LABEL_MAP in the script."
            )
        return mapped.astype(int).values


def make_weighted_sampler(df: pd.DataFrame, label_col: str) -> WeightedRandomSampler:
    labels       = normalise_labels(df[label_col])
    class_counts = np.bincount(labels)
    weights      = 1.0 / class_counts[labels]
    return WeightedRandomSampler(
        torch.tensor(weights, dtype=torch.float), len(weights), replacement=True
    )



# MODEL COMPONENTS
class QwenTextBranch(nn.Module):
    """
    Extracts sentence embeddings from Qwen3.5-2B (decoder-only / causal LM).
    Strategy: mean-pool over non-padding token hidden states from the last layer.
    Qwen3.5-2B hidden size = 2048.
    """
    QWEN_HIDDEN = 2048   # Qwen3.5-2B actual hidden size

    def __init__(self, model_name: str, hidden_dim: int, dropout: float):
        super().__init__()
        self.encoder = AutoModelForCausalLM.from_pretrained(
            model_name,
            output_hidden_states=True,
            torch_dtype=torch.bfloat16,  # Qwen3.5-2B is bfloat16 native
        )
        # Freeze all but the last 2 transformer layers to save memory
        # and avoid over-fitting on a small dataset
        for name, param in self.encoder.named_parameters():
            layer_idx = None
            for part in name.split('.'):
                if part.isdigit():
                    layer_idx = int(part)
                    break
            total_layers = self.encoder.config.num_hidden_layers
            if layer_idx is None or layer_idx < total_layers - 2:
                param.requires_grad = False
        self.proj = nn.Sequential(
            nn.Linear(self.QWEN_HIDDEN, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # Model stored in bfloat16; autocast handles dtype alignment
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        last_hidden = out.hidden_states[-1]  # [B, T, 1536]
        # Mean-pool over non-padding positions
        mask_exp = attention_mask.unsqueeze(-1).float()   # [B, T, 1]
        summed   = (last_hidden.float() * mask_exp).sum(dim=1)  # [B, 1536]
        lengths  = mask_exp.sum(dim=1).clamp(min=1e-9)          # [B, 1]
        pooled   = summed / lengths                              # [B, 1536]
        return self.proj(pooled)                                 # [B, hidden_dim]


class CLIPVisualBranch(nn.Module):
    def __init__(self, model_name: str, hidden_dim: int, dropout: float):
        super().__init__()
        self.clip = CLIPModel.from_pretrained(model_name)
        for p in self.clip.parameters():
            p.requires_grad = False
        self.proj = nn.Sequential(
            nn.Linear(768, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )

    def forward(self, pixel_values):
        with torch.no_grad():
            out = self.clip.vision_model(pixel_values=pixel_values)
            # pooler_output is the [CLS] token projected to the joint embed space
            feats = self.clip.visual_projection(out.pooler_output)  # [B, 768]
            feats = F.normalize(feats, dim=-1)
        return self.proj(feats)


class GatedFusion(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.gate  = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
        self.ffn   = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, vis, txt):
        v = vis.unsqueeze(1)
        t = txt.unsqueeze(1)
        attn_out, _ = self.cross_attn(v, t, t)
        v     = self.norm1(v + self.drop(attn_out))
        g     = self.gate(torch.cat([v.squeeze(1), t.squeeze(1)], dim=-1))
        fused = g * v.squeeze(1) + (1 - g) * t.squeeze(1)
        fused = self.norm2(fused + self.drop(self.ffn(fused)))
        return fused



# MAIN MODEL
class TamilHybridClassifier(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        logger.info(f"Loading Qwen  : {cfg.qwen_model}")
        self.text_branch = QwenTextBranch(cfg.qwen_model, cfg.hidden_dim, cfg.dropout)
        logger.info(f"Loading CLIP  : {cfg.clip_model}")
        self.vis_branch  = CLIPVisualBranch(cfg.clip_model, cfg.hidden_dim, cfg.dropout)
        self.fusion      = GatedFusion(cfg.hidden_dim, cfg.num_heads, cfg.dropout)
        self.head        = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim // 2),
            nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim // 2, 2),
        )
        self.log_temp = nn.Parameter(torch.log(torch.tensor(1.5)))

    def forward(self, pixel_values, input_ids, attention_mask):
        vis    = self.vis_branch(pixel_values)
        txt    = self.text_branch(input_ids, attention_mask)
        fused  = self.fusion(vis, txt)
        logits = self.head(fused)
        probs  = F.softmax(logits / torch.exp(self.log_temp), dim=-1)
        return logits, probs



# LOSS
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25, label_smoothing=0.1):
        super().__init__()
        self.gamma = gamma; self.alpha = alpha; self.ls = label_smoothing

    def forward(self, logits, targets):
        ce  = F.cross_entropy(logits, targets, label_smoothing=self.ls, reduction="none")
        pt  = torch.exp(-ce)
        fl  = (1 - pt) ** self.gamma * ce
        a_t = torch.where(targets == 1, torch.full_like(fl, self.alpha), torch.full_like(fl, 1 - self.alpha))
        return (a_t * fl).mean()



# TRAINER
class TamilTrainer:
    def __init__(self, model, cfg, device):
        self.model = model; self.cfg = cfg; self.device = device
        self.best_f1 = 0.0; self.history = []

        # Only the last 2 Qwen layers + proj are trainable; everything else frozen
        qwen_params  = [p for p in model.text_branch.encoder.parameters() if p.requires_grad]
        other_params = [p for p in model.parameters()
                        if p.requires_grad and not any(p is q for q in qwen_params)]
        self.optimizer = AdamW(
            [{"params": qwen_params,  "lr": cfg.lr_muril},   # reuse lr_muril slot
             {"params": other_params, "lr": cfg.lr_head}],
            weight_decay=cfg.weight_decay,
        )
        self.criterion = FocalLoss(2.0, 0.25, cfg.label_smoothing)
        # GradScaler is incompatible with bfloat16; use plain autocast instead
        self.use_bf16  = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    def _run(self, loader, scheduler=None, train=True):
        self.model.train(train)
        loss_sum, preds, labels = 0.0, [], []
        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for batch in tqdm(loader, desc="Train" if train else "Eval ", leave=False):
                pv   = batch["pixel_values"].to(self.device)
                ids  = batch["input_ids"].to(self.device)
                mask = batch["attention_mask"].to(self.device)
                lbl  = batch["label"].to(self.device)
                dtype = torch.bfloat16 if self.use_bf16 else torch.float32
                with torch.autocast(device_type="cuda", dtype=dtype, enabled=self.use_bf16):
                    logits, probs = self.model(pv, ids, mask)
                    loss = self.criterion(logits, lbl)
                if train:
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    if scheduler: scheduler.step()
                loss_sum += loss.item()
                preds.extend(probs.argmax(-1).cpu().numpy())
                labels.extend(lbl.cpu().numpy())
        p, r, f1p, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
        return {
            "loss":     round(loss_sum / len(loader), 4),
            "macro_f1": round(f1_score(labels, preds, average="macro", zero_division=0), 4),
            "f1_pos":   round(f1p, 4), "precision": round(p, 4), "recall": round(r, 4),
        }

    def train(self, train_loader, dev_loader):
        total   = len(train_loader) * self.cfg.epochs
        warmup  = int(total * self.cfg.warmup_ratio)
        sched   = get_cosine_schedule_with_warmup(self.optimizer, warmup, total)
        for epoch in range(1, self.cfg.epochs + 1):
            logger.info(f"\n{'='*55}\nEpoch {epoch}/{self.cfg.epochs}\n{'='*55}")
            tr = self._run(train_loader, sched, train=True)
            dv = self._run(dev_loader,   None,  train=False)
            logger.info(f"Train | loss={tr['loss']}  macro_f1={tr['macro_f1']}  f1_pos={tr['f1_pos']}")
            logger.info(f"Dev   | loss={dv['loss']}  macro_f1={dv['macro_f1']}  f1_pos={dv['f1_pos']}  P={dv['precision']}  R={dv['recall']}")
            self.history.append({"epoch": epoch, "train": tr, "dev": dv})
            if dv["macro_f1"] >= self.best_f1:
                self.best_f1 = dv["macro_f1"]
                path = os.path.join(self.cfg.checkpoint_dir, "best_chin_model_irish.pt")
                torch.save({"epoch": epoch, "model_state": self.model.state_dict(), "metrics": dv}, path)
                logger.info(f"  checkmark Best saved -> {path}  (macro_f1={self.best_f1:.4f})")
        return self.history



# INFERENCE
@torch.no_grad()
def predict(model, loader, device, threshold=0.5):
    model.eval()
    ids_out, preds_out, probs_out = [], [], []
    for batch in tqdm(loader, desc="Predicting"):
        pv   = batch["pixel_values"].to(device)
        ids  = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        _, probs = model(pv, ids, mask)
        preds = (probs[:, 1] >= threshold).long().cpu().numpy()
        ids_out.extend(batch["image_id"])
        preds_out.extend(preds)
        probs_out.extend(probs[:, 1].cpu().numpy())
    return pd.DataFrame({
        "image_id":      ids_out,
        "label":         preds_out,
        "prob_misogyny": [round(float(p), 4) for p in probs_out],
    })


def find_best_threshold(probs, labels):
    best_f1, best_t = 0.0, 0.5
    for t in np.linspace(0.25, 0.75, 50):
        preds = (probs >= t).astype(int)
        f1    = f1_score(labels, preds, average="macro", zero_division=0)
        if f1 > best_f1: best_f1, best_t = f1, float(t)
    logger.info(f"Optimal threshold: {best_t:.3f}  ->  macro F1 = {best_f1:.4f}")
    return best_t



# SUBMISSION HELPERS
def save_task_a(pred_df, path):
    pred_df[["image_id", "label"]].to_csv(path, index=False)
    logger.info(f"Task A -> {path}  ({len(pred_df)} rows)")



# MAIN
def main():
    torch.manual_seed(CFG.seed)
    np.random.seed(CFG.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    os.makedirs(CFG.checkpoint_dir, exist_ok=True)
    os.makedirs(CFG.output_dir,     exist_ok=True)

    # Each split folder contains its images AND its CSV together
    # data/train/  ->  <id>.jpg  +  train.csv
    # data/dev/    ->  <id>.jpg  +  dev.csv
    # data/test/   ->  <id>.jpg  +  test.csv
    train_dir = os.path.join(CFG.data_dir, "train")
    dev_dir   = os.path.join(CFG.data_dir, "dev")
    test_dir  = os.path.join(CFG.data_dir, "test")

    train_df = load_split_csv(train_dir, CFG.train_csv)
    dev_df   = load_split_csv(dev_dir,   CFG.dev_csv)
    test_df  = load_split_csv(test_dir,  CFG.test_csv)

    logger.info(f"Rows  -- train: {len(train_df)}  dev: {len(dev_df)}  test: {len(test_df)}")
    logger.info(f"Columns (train): {list(train_df.columns)}")
    logger.info(f"Label dist (train):\n{train_df[CFG.col_label].value_counts().to_string()}")

    tokenizer = AutoTokenizer.from_pretrained(CFG.qwen_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token   # Qwen has no pad token by default
    clip_proc = CLIPProcessor.from_pretrained(CFG.clip_model)

    # image_dir = split folder (images live there alongside the CSV)
    train_ds = MemeDataset(train_df, train_dir, tokenizer, clip_proc, CFG, "train")
    dev_ds   = MemeDataset(dev_df,   dev_dir,   tokenizer, clip_proc, CFG, "dev")
    test_ds  = MemeDataset(test_df,  test_dir,  tokenizer, clip_proc, CFG, "test")

    sampler = make_weighted_sampler(train_df.dropna(subset=[CFG.col_label]), CFG.col_label)
    train_loader = DataLoader(train_ds, batch_size=CFG.batch_size, sampler=sampler,
                              collate_fn=collate_fn, num_workers=4, pin_memory=True)
    dev_loader   = DataLoader(dev_ds,   batch_size=CFG.batch_size, shuffle=False,
                              collate_fn=collate_fn, num_workers=4)
    test_loader  = DataLoader(test_ds,  batch_size=CFG.batch_size, shuffle=False,
                              collate_fn=collate_fn, num_workers=4)

    model = TamilHybridClassifier(CFG).to(device)
    logger.info(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    trainer = TamilTrainer(model, CFG, device)
    history = trainer.train(train_loader, dev_loader)

    ckpt = torch.load(os.path.join(CFG.checkpoint_dir, "best_chin_model_irish.pt"), map_location=device)
    model.load_state_dict(ckpt["model_state"])
    logger.info(f"Loaded epoch {ckpt['epoch']} (macro_f1={ckpt['metrics']['macro_f1']:.4f})")

    # Threshold tuning on dev
    dev_pred   = predict(model, dev_loader, device)
    dev_labels = normalise_labels(dev_df.dropna(subset=[CFG.col_label])[CFG.col_label])
    threshold  = find_best_threshold(dev_pred["prob_misogyny"].values, dev_labels)

    dev_pred["label"] = (dev_pred["prob_misogyny"] >= threshold).astype(int)
    logger.info("\nDev Classification Report:\n" +
        classification_report(dev_labels, dev_pred["label"].values,
                              target_names=["not-misogyny", "misogyny"]))

    test_pred = predict(model, test_loader, device, threshold=threshold)
    test_pred["label"] = (test_pred["prob_misogyny"] >= threshold).astype(int)

    save_task_a(test_pred, os.path.join(CFG.output_dir, "chinese_submission_irish.csv"))

    with open(os.path.join(CFG.output_dir, "training_chinese_history_irish.json"), "w") as f:
        json.dump(history, f, indent=2)

    logger.info("\nDone. Check ./outputs/ for submission files.")


if __name__ == "__main__":
    main()
