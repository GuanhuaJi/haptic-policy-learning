from huggingface_hub import hf_hub_download
import os
import argparse

# === CONFIG ===
repo_id = "EDGE-qy/CG"
filenames = [
    "demo_00_highres.hdf5",
    # "demo_01_highres.hdf5",
    # "demo_02_highres.hdf5",
    # "demo_10_highres.hdf5",
    # "demo_11_highres.hdf5",
    # "demo_12_highres.hdf5",
    # "demo_20_highres.hdf5",
    # "demo_21_highres.hdf5",
    # "demo_22_highres.hdf5",
]

# Parse command line arguments
parser = argparse.ArgumentParser(description="Download datasets from Hugging Face")
parser.add_argument("--save_dir", type=str, default="downloaded_datasets", 
                    help="Directory where the downloaded files will be saved (default: downloaded_datasets)")
args = parser.parse_args()

save_dir = args.save_dir

os.makedirs(save_dir, exist_ok=True)

# === Download each file ===
for fname in filenames:
    print(f"Downloading: {fname}")
    path = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=fname,
    )

    # Copy from cache to your target folder
    final_path = os.path.join(save_dir, fname)
    if not os.path.exists(final_path):
        with open(path, "rb") as src, open(final_path, "wb") as dst:
            dst.write(src.read())
        print(f"✔ Saved to {final_path}")
    else:
        print(f"✔ Already exists: {final_path}")
