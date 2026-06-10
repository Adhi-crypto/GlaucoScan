import os

proc_dir = os.path.join("data","processed","train")
for label in sorted(os.listdir(proc_dir)):
    path = os.path.join(proc_dir,label)
    if os.path.isdir(path):
        print(f"Train - {label}: {len([f for f in os.listdir(path) if f.lower().endswith(('.png','.jpg','.jpeg'))])}")

proc_dir = os.path.join("data","processed","test")
for label in sorted(os.listdir(proc_dir)):
    path = os.path.join(proc_dir,label)
    if os.path.isdir(path):
        print(f"Test  - {label}: {len([f for f in os.listdir(path) if f.lower().endswith(('.png','.jpg','.jpeg'))])}")
