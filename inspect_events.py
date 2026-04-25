import mne

set_path = r"C:\Users\Asus\OneDrive\Desktop\datasets\MM05\p\spoclab\users\szhao\EEG\data\MM05\set_files\Acquisition 232 Data.set"

raw = mne.io.read_raw_eeglab(set_path, preload=False)

events, event_id = mne.events_from_annotations(raw)

print("\nEvent ID Mapping:")
print(event_id)

print("\nFirst 20 Events:")
print(events[:20])