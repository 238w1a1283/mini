import os

root = r"C:\Users\Asus\Desktop\codex\datasets"

print("Searching for ID files...\n")

for dirpath, dirnames, filenames in os.walk(root):
    for file in filenames:
        if "ID" in file.upper():
            print(os.path.join(dirpath, file))

print("\nSearching for Kinect folders...\n")

for dirpath, dirnames, filenames in os.walk(root):
    if "kinect" in dirpath.lower():
        print(dirpath)