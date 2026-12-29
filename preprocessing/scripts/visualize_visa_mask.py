
from PIL import Image

mask_path = r"D:\Major Project\datasets\VisA\candle\Data\Masks\Anomaly\051.png"

output_path = (
    r"D:\Major Project\Enhanced_AA_CLIP_Local"
    r"\preprocessing\reports\VisA_mask_051_enhanced.png"
)

mask = Image.open(mask_path).convert("L")

# Convert every nonzero pixel into white.
binary_mask = mask.point(lambda pixel: 255 if pixel > 0 else 0)

binary_mask.save(output_path)

print("Original maximum value:", max(mask.getdata()))
print("Enhanced mask maximum value:", max(binary_mask.getdata()))
print("Defect pixels:", sum(p > 0 for p in binary_mask.getdata()))
print("Saved:", output_path)
