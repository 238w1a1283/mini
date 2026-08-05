import scipy.io

file_path = r"C:\Users\Asus\Desktop\codex\datasets\MM05\p\spoclab\users\szhao\EEG\data\MM05\epoch_inds.mat"

mat = scipy.io.loadmat(file_path)

print("\nMAT Keys:")
print(mat.keys())

print("\nVariable Shapes:")

for k, v in mat.items():
    if not k.startswith("__"):
        try:
            print(k, v.shape)
        except:
            print(k)
            