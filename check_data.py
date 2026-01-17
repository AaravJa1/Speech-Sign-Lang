import os
import json

# --- CONFIG ---
VIDEOS_ROOT = 'videos'  # Folder containing your 11,912 files
JSON_PATH = 'WLASL_v0.3.json'

print("🔍 Scanning 11,000+ files to find the best words...")

# 1. Index all files (fixing the "00632" vs "632" issue)
file_map = {}
for root, dirs, files in os.walk(VIDEOS_ROOT):
    for file in files:
        if file.endswith(".mp4"):
            # Strip zeros to ensure "00632.mp4" matches ID "632"
            clean_id = file.split('.')[0].lstrip('0')
            if not clean_id: clean_id = "0"
            file_map[clean_id] = True

print(f"✅ Indexed {len(file_map)} unique video IDs from your folder.")

# 2. Count videos per word
print("📊 Matching with JSON...")
with open(JSON_PATH, 'r') as f:
    wlasl_data = json.load(f)

word_stats = []

for entry in wlasl_data:
    word = entry['gloss']
    count = 0
    for instance in entry['instances']:
        video_id = str(instance['video_id']).lstrip('0')  # Clean JSON ID too

        if video_id in file_map:
            count += 1

    # Only keep words with at least 15 videos
    if count >= 15:
        word_stats.append((word, count))

# 3. Print the Champions
word_stats.sort(key=lambda x: x[1], reverse=True)

print("\n🏆 TOP 20 WORDS YOU SHOULD USE 🏆")
print("-" * 30)
top_words = []
for i, (word, count) in enumerate(word_stats[:20]):
    print(f"{i + 1}. {word:<15} : {count} videos")
    top_words.append(word)

print("-" * 30)
print("\n📋 COPY THIS LIST FOR YOUR CODE:")
print(f"TARGET_WORDS = {top_words}")