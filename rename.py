import os

ROOT_DIR = "dataset_formated"   # thư mục cha chứa các folder test_xxx
START_INDEX = 1        # bắt đầu đánh số từ 1
EXT = ".png"           # đuôi file output (giữ .png cho MNIST style)

def rename_files():
    for folder in os.listdir(ROOT_DIR):
        folder_path = os.path.join(ROOT_DIR, folder)

        if not os.path.isdir(folder_path):
            continue

        # chỉ xử lý folder dạng test_xxx
        if not folder.startswith("test_"):
            continue

        writer_name = folder.replace("test_", "")
        print(f"\nProcessing folder: {folder} → writer = {writer_name}")

        images = sorted([
            f for f in os.listdir(folder_path)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ])

        for idx, old_name in enumerate(images, start=START_INDEX):
            new_name = f"{writer_name}_{idx:04d}{EXT}"

            old_path = os.path.join(folder_path, old_name)
            new_path = os.path.join(folder_path, new_name)

            # tránh overwrite
            if os.path.exists(new_path):
                print(f"  ⚠️  Skip (exists): {new_name}")
                continue

            os.rename(old_path, new_path)
            print(f"  {old_name} → {new_name}")

    print("\n✓ DONE renaming all files")


if __name__ == "__main__":
    rename_files()
