from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 1600, 900
BACKGROUND = "#ffffff"
PURPLE = "#3c2f92"
BLUE = "#dce9ff"
BLUE_BORDER = "#546dba"
GREEN = "#cceee9"
GREEN_BORDER = "#3a7f76"
RED = "#fde4e2"
RED_BORDER = "#9d5a50"
ORANGE = "#c87800"
TEXT = "#252525"
ARROW = "#303030"
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
]
BOLD_CANDIDATES = [
    r"C:\Windows\Fonts\segoeuibold.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
]


def font(size, bold=False):
    candidates = BOLD_CANDIDATES if bold else FONT_CANDIDATES
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def rounded_box(draw, box, fill, outline, radius=8, width=3):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def centered_text(draw, box, text, text_font=None, fill=TEXT, font=None):
    if text_font is None:
        text_font = font
    left, top, right, bottom = box
    bbox = draw.textbbox((0, 0), text, font=text_font)
    x = left + (right - left - (bbox[2] - bbox[0])) / 2
    y = top + (bottom - top - (bbox[3] - bbox[1])) / 2 - bbox[1]
    draw.text((x, y), text, font=text_font, fill=fill)


def arrow(draw, x1, y1, x2, y2):
    draw.line((x1, y1, x2, y2), fill=ARROW, width=4)
    draw.polygon([(x2, y2), (x2 - 17, y2 - 7), (x2 - 17, y2 + 7)], fill=ARROW)


image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
draw = ImageDraw.Draw(image)

title_font = font(38, bold=True)
section_font = font(25)
layer_font = font(24, bold=True)
detail_font = font(19)
caption_font = font(25)

draw.text((75, 35), "3. Complete model architecture", font=title_font, fill=PURPLE)

rounded_box(draw, (75, 100, 690, 145), BLUE, BLUE_BORDER)
rounded_box(draw, (710, 100, 1090, 145), GREEN, GREEN_BORDER)
rounded_box(draw, (1110, 100, 1515, 145), RED, RED_BORDER)

centered_text(draw, (75, 100, 690, 145), "Encoder (128 x 128 x 3 to 256-D latent)", font=section_font, fill="#182a63")
centered_text(draw, (710, 100, 1090, 145), "Reconstruction (CNN)", font=section_font, fill="#1f554c")
centered_text(draw, (1110, 100, 1515, 145), "Anomaly detector (decision)", font=section_font, fill="#7c3b32")

top = 175
boxes = [
    (95, 178, 205, 560, "#ffffff", "#6f7c91", "Input", "128"),
    (245, 205, 355, 560, "#f1efff", "#5d56a6", "Conv2D", "32"),
    (395, 235, 505, 560, "#f1efff", "#5d56a6", "Conv2D", "64"),
    (545, 268, 655, 560, "#fff0dd", "#9a773b", "Conv2D", "128"),
    (695, 300, 805, 560, "#fffdf2", "#6b6b68", "Conv2D", "256"),
]

for left, top_box, right, bottom, fill, outline, label, details in boxes:
    draw.rounded_rectangle((left, top_box, right, bottom), radius=9, fill=fill, outline=outline, width=3)

# Encoder/latent visual stages
latent_y = 445
rounded_box(draw, (835, 285, 925, 560), "#ffffff", "#6b6b68", radius=9)
rounded_box(draw, (955, 330, 1045, 560), "#dff7f4", GREEN_BORDER, radius=9)
draw.rounded_rectangle((968, 343, 1058, 573), radius=9, fill="#bde7e1", outline=GREEN_BORDER, width=3)

# Decoder stages
rounded_box(draw, (1078, 195, 1168, 560), "#f2fbf8", GREEN_BORDER, radius=9)
draw.rounded_rectangle((1091, 208, 1181, 573), radius=9, fill="#cceee9", outline=GREEN_BORDER, width=3)
rounded_box(draw, (1211, 280, 1301, 560), "#fff1ed", RED_BORDER, radius=9)
rounded_box(draw, (1331, 210, 1421, 560), "#fff1ed", RED_BORDER, radius=9)

# Output circle
draw.ellipse((1450, 385, 1530, 465), fill="#ffffff", outline="#9d5a50", width=3)
centered_text(draw, (1450, 385, 1530, 465), "P", font=font(26, bold=True), fill="#7c3b32")

# Main arrows
arrow(draw, 205, 470, 238, 470)
arrow(draw, 355, 470, 388, 470)
arrow(draw, 505, 470, 538, 470)
arrow(draw, 655, 470, 688, 470)
arrow(draw, 805, 470, 828, 470)
arrow(draw, 925, 470, 948, 470)
arrow(draw, 1045, 470, 1071, 470)
arrow(draw, 1168, 470, 1204, 470)
arrow(draw, 1301, 470, 1324, 470)
arrow(draw, 1421, 470, 1443, 425)

# Layer labels
labels = [
    (95, 580, 205, "Input"),
    (245, 580, 355, "Conv2D"),
    (395, 580, 505, "Conv2D"),
    (545, 580, 655, "Conv2D"),
    (695, 580, 805, "Conv2D"),
    (835, 580, 925, "Flatten"),
    (955, 580, 1045, "Latent"),
    (1078, 580, 1181, "Decoder"),
    (1211, 580, 1301, "Dropout"),
    (1331, 580, 1421, "Dense"),
]
for left, top_label, right, text in labels:
    centered_text(draw, (left, top_label, right, top_label + 35), text, font=layer_font)

# Details below names
details = [
    (95, 620, 205, "128"),
    (245, 620, 355, "32, ReLU"),
    (395, 620, 505, "64, ReLU"),
    (545, 620, 655, "128, ReLU"),
    (695, 620, 805, "256, ReLU"),
    (835, 620, 925, "16,384"),
    (955, 620, 1045, "256"),
    (1078, 620, 1181, "Upsample"),
    (1211, 620, 1301, "0.3"),
    (1331, 620, 1421, "32, ReLU"),
]
for left, top_detail, right, text in details:
    centered_text(draw, (left, top_detail, right, top_detail + 30), text, font=detail_font)

# Output label
centered_text(draw, (1440, 475, 1540, 515), "Output", font=layer_font)
centered_text(draw, (1440, 515, 1540, 545), "1, Sigmoid", font=detail_font)

# Direction arrows in latent/decoder for visual style
draw.line((1000, 385, 1000, 445), fill=ORANGE, width=4)
draw.polygon([(1000, 445), (992, 430), (1008, 430)], fill=ORANGE)
draw.line((1124, 420, 1124, 475), fill=ORANGE, width=4)
draw.polygon([(1124, 420), (1116, 435), (1132, 435)], fill=ORANGE)

# Caption
caption = "Fig. 1: AE-CNN architecture (shapes shown for one sample)"
bbox = draw.textbbox((0, 0), caption, font=caption_font)
draw.text(((WIDTH - (bbox[2] - bbox[0])) / 2, 700), caption, font=caption_font, fill="#555555")

# Size legend
draw.text((75, 790), "Input: 128 x 128 x 3   ->   Encoder: 4 convolution stages   ->   Latent: 256-D",
          font=detail_font, fill="#555555")
draw.text((75, 825), "Latent   ->   Dense/reshape   ->   Upsampling decoder   ->   Output: 128 x 128 x 3",
          font=detail_font, fill="#555555")

output = Path(r"C:\Users\SUPER\Downloads\industrial_anomaly_detection\base_model_architecture.png")
image.save(output, quality=95)
print(output)
