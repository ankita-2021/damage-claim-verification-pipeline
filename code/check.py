import pandas as pd
df = pd.read_csv('../dataset/sample_claims.csv')
# for i in [1,2,4,13,17,18,19]:
for i in [7, 13, 17, 18, 19]:
    row = df.iloc[i]
    print(f"Row {i+1} | {row['user_id']} | {row['claim_object']}")
    print(f"Claim: {row['user_claim'][:150]}")
    print(f"Expected: {row['claim_status']}")
    print(f"Images: {row['image_paths']}")
    print()
    
from PIL import Image
import os

cases = {
    8: 'images/sample/case_008/img_1.jpg',
    14: 'images/sample/case_014/img_1.jpg', 
    18: 'images/sample/case_018/img_1.jpg',
    19: 'images/sample/case_019/img_1.jpg',
    20: 'images/sample/case_020/img_1.jpg',
}

for row, path in cases.items():
    full = f'../dataset/{path}'
    print(f"Row {row}: {full} — exists: {os.path.exists(full)}")
    if os.path.exists(full):
        img = Image.open(full)
        print(f"  Size: {img.size}, Mode: {img.mode}")