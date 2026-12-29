
from pathlib import Path
import csv

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode


# =========================================================
# DATASET CONFIGURATION
# =========================================================

DATA_ROOTS = {
    "MVTec": Path(r"D:\Major Project\datasets\MVtec"),

    "VisA": Path(r"D:\Major Project\datasets\VisA"),

    "MPDD": Path(r"D:\Major Project\datasets\MPDD"),

    "BTAD": Path(
        r"D:\Major Project\datasets\BTAD\BTech_Dataset_transformed"
    ),
}

VISA_PROTOCOLS = {
    "1cls": "1cls.csv",
    "2cls_fewshot": "2cls_fewshot.csv",
    "2cls_highshot": "2cls_highshot.csv",
}

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
}

CLIP_MEAN = (
    0.48145466,
    0.4578275,
    0.40821073,
)

CLIP_STD = (
    0.26862954,
    0.26130258,
    0.27577711,
)


# =========================================================
# IMAGE TRANSFORMS
# =========================================================

def build_transforms(image_size=336):

    image_transform = transforms.Compose([
        transforms.Resize(
            (image_size, image_size),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=CLIP_MEAN,
            std=CLIP_STD,
        ),
    ])

    mask_transform = transforms.Compose([
        transforms.Resize(
            (image_size, image_size),
            interpolation=InterpolationMode.NEAREST,
        ),
        transforms.ToTensor(),
    ])

    return image_transform, mask_transform


# =========================================================
# FILE HELPERS
# =========================================================

def list_images(folder):

    folder = Path(folder)

    if not folder.exists():
        return []

    return sorted([
        path
        for path in folder.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    ])


def find_mask(mask_folder, image_path):

    """
    Find the mask corresponding to an image.

    Supports:
        MVTec: 000.png -> 000_mask.png
        MPDD:  image and mask with matching stems
        BTAD:  image and mask with matching stems
    """

    mask_folder = Path(mask_folder)
    image_path = Path(image_path)

    if not mask_folder.exists():
        return None

    candidates = [
        image_path.stem + "_mask",
        image_path.stem,
    ]

    for candidate in candidates:

        matches = sorted(
            mask_folder.glob(candidate + ".*")
        )

        for match in matches:

            if (
                match.is_file()
                and match.suffix.lower() in IMAGE_EXTENSIONS
            ):
                return match

    return None


def make_record(
    image_path,
    mask_path,
    label,
    class_name,
    dataset_name,
):

    return {
        "image_path": Path(image_path),

        "mask_path": (
            Path(mask_path)
            if mask_path is not None
            else None
        ),

        "label": int(label),

        "class_name": str(class_name),

        "dataset_name": str(dataset_name),
    }


# =========================================================
# MVTec, MPDD AND BTAD RECORD CREATION
# =========================================================

def build_folder_records(dataset_name, split):

    root = DATA_ROOTS[dataset_name]

    if not root.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {root}"
        )

    records = []

    categories = sorted([
        path
        for path in root.iterdir()
        if (
            path.is_dir()
            and path.name != "MPDD"
        )
    ])

    if not categories:
        raise RuntimeError(
            f"No categories found in: {root}"
        )

    for category_dir in categories:

        category = category_dir.name

        # -------------------------------------------------
        # TRAINING: NORMAL IMAGES ONLY
        # -------------------------------------------------

        if split == "train":

            if dataset_name == "BTAD":

                normal_folder = (
                    category_dir / "train" / "ok"
                )

            else:

                normal_folder = (
                    category_dir / "train" / "good"
                )

            if not normal_folder.exists():
                raise FileNotFoundError(
                    f"Training folder not found: {normal_folder}"
                )

            images = list_images(normal_folder)

            for image_path in images:

                records.append(
                    make_record(
                        image_path=image_path,
                        mask_path=None,
                        label=0,
                        class_name=category,
                        dataset_name=dataset_name,
                    )
                )

        # -------------------------------------------------
        # TESTING: NORMAL + ANOMALOUS IMAGES
        # -------------------------------------------------

        elif split == "test":

            test_folder = category_dir / "test"

            ground_truth_folder = (
                category_dir / "ground_truth"
            )

            if not test_folder.exists():
                raise FileNotFoundError(
                    f"Test folder not found: {test_folder}"
                )

            defect_folders = sorted([
                path
                for path in test_folder.iterdir()
                if path.is_dir()
            ])

            for defect_folder in defect_folders:

                defect_name = defect_folder.name

                # Dataset-specific normal folder name.
                if dataset_name == "BTAD":
                    is_normal = defect_name.lower() == "ok"
                else:
                    is_normal = defect_name.lower() == "good"

                images = list_images(defect_folder)

                for image_path in images:

                    if is_normal:

                        label = 0
                        mask_path = None

                    else:

                        label = 1

                        mask_folder = (
                            ground_truth_folder / defect_name
                        )

                        mask_path = find_mask(
                            mask_folder,
                            image_path,
                        )

                        if mask_path is None:
                            raise FileNotFoundError(
                                "Anomaly mask not found.\n"
                                f"Dataset: {dataset_name}\n"
                                f"Category: {category}\n"
                                f"Image: {image_path}\n"
                                f"Expected mask folder: {mask_folder}"
                            )

                    records.append(
                        make_record(
                            image_path=image_path,
                            mask_path=mask_path,
                            label=label,
                            class_name=category,
                            dataset_name=dataset_name,
                        )
                    )

        else:

            raise ValueError(
                "split must be 'train' or 'test'"
            )

    return records


# =========================================================
# VisA OFFICIAL CSV RECORD CREATION
# =========================================================

def build_visa_records(
    split,
    protocol="1cls",
    normal_only=True,
):

    if protocol not in VISA_PROTOCOLS:
        raise ValueError(
            f"Unknown VisA protocol: {protocol}. "
            f"Available: {list(VISA_PROTOCOLS.keys())}"
        )

    root = DATA_ROOTS["VisA"]

    csv_path = (
        root
        / "split_csv"
        / VISA_PROTOCOLS[protocol]
    )

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"VisA CSV not found: {csv_path}"
        )

    records = []

    with csv_path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "object",
            "split",
            "label",
            "image",
            "mask",
        }

        if not required_columns.issubset(
            set(reader.fieldnames or [])
        ):

            raise ValueError(
                f"Invalid VisA CSV columns: {reader.fieldnames}"
            )

        for row in reader:

            row_split = row["split"].strip().lower()

            if row_split != split:
                continue

            label_text = (
                row["label"].strip().lower()
            )

            if label_text not in (
                "normal",
                "anomaly",
            ):

                raise ValueError(
                    f"Unknown VisA label: {label_text}"
                )

            label = (
                0 if label_text == "normal" else 1
            )

            # Normal-only training protocol.
            if (
                split == "train"
                and normal_only
                and label == 1
            ):
                continue

            image_path = root / row["image"]

            if not image_path.is_file():
                raise FileNotFoundError(
                    f"VisA image not found: {image_path}"
                )

            mask_value = (
                row.get("mask") or ""
            ).strip()

            mask_path = (
                root / mask_value
                if mask_value
                else None
            )

            if label == 1:

                if mask_path is None:
                    raise ValueError(
                        f"Anomaly mask path missing: {image_path}"
                    )

                if not mask_path.is_file():
                    raise FileNotFoundError(
                        f"VisA mask file not found: {mask_path}"
                    )

            records.append(
                make_record(
                    image_path=image_path,
                    mask_path=mask_path,
                    label=label,
                    class_name=row["object"],
                    dataset_name="VisA",
                )
            )

    return records


# =========================================================
# UNIFIED DATASET CLASS
# =========================================================

class IndustrialAnomalyDataset(Dataset):

    def __init__(
        self,
        dataset_name,
        split="train",
        image_size=336,
        visa_protocol="1cls",
        normal_only=True,
    ):

        if dataset_name not in DATA_ROOTS:
            raise ValueError(
                f"Unknown dataset: {dataset_name}"
            )

        if split not in ("train", "test"):
            raise ValueError(
                "split must be 'train' or 'test'"
            )

        self.dataset_name = dataset_name

        self.split = split

        self.image_size = image_size

        self.normal_only = normal_only

        # Build records.
        if dataset_name == "VisA":

            self.records = build_visa_records(
                split=split,
                protocol=visa_protocol,
                normal_only=normal_only,
            )

        else:

            self.records = build_folder_records(
                dataset_name=dataset_name,
                split=split,
            )

        if not self.records:
            raise RuntimeError(
                f"No records found: {dataset_name} | {split}"
            )

        self.image_transform, self.mask_transform = (
            build_transforms(image_size)
        )

        normal_count = sum(
            record["label"] == 0
            for record in self.records
        )

        anomaly_count = sum(
            record["label"] == 1
            for record in self.records
        )

        print(
            f"{dataset_name} | {split} | "
            f"Images: {len(self.records)}"
        )

        print(
            f"Normal: {normal_count} | "
            f"Anomalous: {anomaly_count}"
        )

    def __len__(self):

        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        # -------------------------------------------------
        # LOAD IMAGE
        # -------------------------------------------------

        with Image.open(record["image_path"]) as image:

            image = ImageOps.exif_transpose(
                image
            ).convert("RGB")

            image_tensor = self.image_transform(
                image
            )

        # -------------------------------------------------
        # LOAD MASK
        # -------------------------------------------------

        if record["mask_path"] is not None:

            with Image.open(record["mask_path"]) as mask:

                mask = mask.convert("L")

                mask_tensor = self.mask_transform(
                    mask
                )

            # Binary mask.
            mask_tensor = (
                mask_tensor > 0
            ).float()

        else:

            mask_tensor = torch.zeros(
                1,
                self.image_size,
                self.image_size,
                dtype=torch.float32,
            )

        mask_valid = bool(
            mask_tensor.any().item()
        )

        # -------------------------------------------------
        # RETURN SAMPLE
        # -------------------------------------------------

        return {
            "image": image_tensor,

            "mask": mask_tensor,

            "label": torch.tensor(
                record["label"],
                dtype=torch.long,
            ),

            "mask_valid": torch.tensor(
                mask_valid,
                dtype=torch.bool,
            ),

            "class_name": record["class_name"],

            "dataset_name": record["dataset_name"],

            "image_path": str(
                record["image_path"]
            ),

            "mask_path": (
                str(record["mask_path"])
                if record["mask_path"] is not None
                else ""
            ),
        }


# =========================================================
# DATALOADER FACTORY
# =========================================================

def create_dataloader(
    dataset_name,
    split="train",
    batch_size=2,
    image_size=336,
    visa_protocol="1cls",
    normal_only=True,
    shuffle=None,
    num_workers=0,
):

    dataset = IndustrialAnomalyDataset(
        dataset_name=dataset_name,
        split=split,
        image_size=image_size,
        visa_protocol=visa_protocol,
        normal_only=normal_only,
    )

    if shuffle is None:
        shuffle = split == "train"

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )

    return loader
