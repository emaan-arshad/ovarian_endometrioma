import os
import glob
import pandas as pd

# Configuration Paths - Update these to your exact extracted locations
MMOTU_ROOT_DIR = r"D:\FYP_Endometrioma_Project\data\MMOTU\OTU_2d"
MMOTU_ANNOTATIONS_DIR = os.path.join(MMOTU_ROOT_DIR, "annotations")
MMOTU_OUTPUT_CSV = r"D:\FYP_Endometrioma_Project\data\mmotu_metadata.csv"

def load_class_mappings(root_dir):
    """Parses the MMOTU train and val text files to map Image IDs to their specific tumor classes."""
    class_map = {}
    
    # Typically, MMOTU text files contain lines like: "1000.PNG 1" or "1000 chocolate_cyst"
    txt_files = [os.path.join(root_dir, "train_cls.txt"), os.path.join(root_dir, "val_cls.txt")]
    
    for txt_file in txt_files:
        if not os.path.exists(txt_file):
            print(f"Warning: Could not find label file {txt_file}")
            continue
            
        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    img_filename = parts[0]
                    tumor_class = parts[1]
                    
                    # Extract just the ID (e.g., "1000" from "1000.PNG")
                    img_id = os.path.splitext(img_filename)[0]
                    class_map[img_id] = tumor_class
                    
    return class_map

def main():
    ultrasound_records = []
    
    # 1. Load the tumor class mapping from the text files
    class_mappings = load_class_mappings(MMOTU_ROOT_DIR)
    
    # 2. Find all base PNG images in the annotations folder
    all_files = glob.glob(os.path.join(MMOTU_ANNOTATIONS_DIR, "*.PNG"))
    
    for img_path in all_files:
        # Strictly skip the mask files to avoid processing them as base images
        if "_binary" in img_path:
            continue
            
        img_dir = os.path.dirname(img_path)
        img_name = os.path.basename(img_path)
        img_id = os.path.splitext(img_name)[0]
        
        # 3. Pair the image with its primary binary mask
        mask_path = os.path.join(img_dir, f"{img_id}_binary.PNG")
        
        if os.path.exists(mask_path):
            tumor_class = class_mappings.get(img_id, "unknown")
            
            ultrasound_records.append({
                "Image_ID": img_id,
                "TVUS_Image_Path": img_path,
                "TVUS_Mask_Path": mask_path,
                "Tumor_Type": tumor_class
            })
            
    df = pd.DataFrame(ultrasound_records)
    
    # 4. Export the comprehensive metadata
    os.makedirs(os.path.dirname(MMOTU_OUTPUT_CSV), exist_ok=True)
    df.to_csv(MMOTU_OUTPUT_CSV, index=False)
    
    print(f"Processed {len(df)} ultrasound images with paired masks.")
    print(f"MMOTU metadata saved to: {MMOTU_OUTPUT_CSV}")
    
    if not df.empty:
        print(f"\nTumor Class Distribution:\n{df['Tumor_Type'].value_counts()}")
        
    df = pd.DataFrame(ultrasound_records)
    
    # 4. Filter strictly for the 336 chocolate cyst images (Class '0')
    df = df[df["Tumor_Type"] == "0"]
    
    # 5. Export the comprehensive metadata
    os.makedirs(os.path.dirname(MMOTU_OUTPUT_CSV), exist_ok=True)
    df.to_csv(MMOTU_OUTPUT_CSV, index=False)
    
    print(f"Processed {len(df)} ultrasound images with paired masks.")
    print(f"MMOTU metadata saved to: {MMOTU_OUTPUT_CSV}")
if __name__ == "__main__":
    main()