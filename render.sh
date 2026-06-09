#!/bin/bash
# Render all scenes and concatenate into one video
# Usage: ./render.sh        (high quality 1080p)
#        ./render.sh -ql    (low quality preview)

QUALITY="${1:--qh}"
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

echo "🎬 Rendering all scenes ($QUALITY)..."

SCENES=(
    TitleScene
    KLDivergenceScene
    KLFailureScene
    WassersteinIntroScene
    EarthMoverScene
    ComparisonScene
    GANTrainingScene
    OutroScene
)

for scene in "${SCENES[@]}"; do
    echo "  → Rendering $scene..."
    manim "$QUALITY" --disable_caching main.py "$scene"
done

# Determine output folder based on quality
if [[ "$QUALITY" == *"l"* ]]; then
    VID_DIR="media/videos/main/480p15"
elif [[ "$QUALITY" == *"m"* ]]; then
    VID_DIR="media/videos/main/720p30"
else
    VID_DIR="media/videos/main/1080p60"
fi

# Create concat file for ffmpeg
CONCAT_FILE="$VID_DIR/concat.txt"
> "$CONCAT_FILE"
for scene in "${SCENES[@]}"; do
    echo "file '${scene}.mp4'" >> "$CONCAT_FILE"
done

# Concatenate all scenes
OUTPUT="$VID_DIR/WassersteinVsKL_Full.mp4"
echo "🎞️  Concatenating into $OUTPUT..."
ffmpeg -y -f concat -safe 0 -i "$CONCAT_FILE" -c copy "$OUTPUT" 2>/dev/null

echo "✅ Done! Full video: $OUTPUT"
