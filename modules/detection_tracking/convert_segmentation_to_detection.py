from pathlib import Path
import shutil

SOURCE = Path("data/dataset/download/SIH Surveillance Person Detectio.v1i.yolov8 (1)")
OUTPUT = Path("data/dataset/detection_dataset")

splits = ["train", "valid", "test"]

for split in splits:
    source_images = SOURCE / split / "images"
    source_labels = SOURCE / split / "labels"

    output_images = OUTPUT / split / "images"
    output_labels = OUTPUT / split / "labels"

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    converted = 0

    for label_file in source_labels.glob("*.txt"):
        output_label = output_labels / label_file.name

        new_lines = []

        with open(label_file, "r") as f:
            for line in f:
                values = line.strip().split()

                if len(values) < 7:
                    print(f"Skipping invalid line: {label_file}")
                    continue

                class_id = values[0]

                coords = list(map(float, values[1:]))

                xs = coords[0::2]
                ys = coords[1::2]

                if not xs or not ys:
                    continue

                xmin = min(xs)
                xmax = max(xs)
                ymin = min(ys)
                ymax = max(ys)

                x_center = (xmin + xmax) / 2
                y_center = (ymin + ymax) / 2
                width = xmax - xmin
                height = ymax - ymin

                new_lines.append(
                    f"{class_id} "
                    f"{x_center:.6f} "
                    f"{y_center:.6f} "
                    f"{width:.6f} "
                    f"{height:.6f}\n"
                )

        with open(output_label, "w") as f:
            f.writelines(new_lines)

        # Find corresponding image
        image_extensions = [".jpg", ".jpeg", ".png"]

        copied = False

        for ext in image_extensions:
            image_file = source_images / (label_file.stem + ext)

            if image_file.exists():
                shutil.copy2(image_file, output_images / image_file.name)
                copied = True
                break

        if copied:
            converted += 1
        else:
            print(f"WARNING: image not found for {label_file.name}")

    print(f"{split}: converted {converted} labels")


# Create data.yaml
yaml_content = """train: ../detection_dataset/train/images
val: ../detection_dataset/valid/images
test: ../detection_dataset/test/images

nc: 1
names: ['person']
"""

with open(OUTPUT / "data.yaml", "w") as f:
    f.write(yaml_content)

print()
print("================================")
print("CONVERSION COMPLETE")
print("================================")
print(f"Output: {OUTPUT}")