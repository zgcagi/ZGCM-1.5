#!/usr/bin/env python3
"""Build the project page's six-frame gestures from the original Academy mascot."""
from dataclasses import dataclass, replace
from math import atan2, cos, degrees, hypot, pi, radians, sin, sqrt
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

SITE = Path(__file__).resolve().parents[1]
SOURCE = SITE.parent / "shared" / "brand" / "zhongguancun-kangaroo.png"
DEST = SITE / "assets" / "img" / "kangaroo"
SCALE = 2
ORIGIN = (126, 48)
CANVAS = (510 * SCALE, 476 * SCALE)
FRAME = 288
FRAMES = 6
INK = "#392c29"
CREAM = "#fff2d6"
TEAL = "#42746a"


def pixel(point):
    return tuple(round((v + offset) * SCALE) for v, offset in zip(point, ORIGIN))


def blank():
    return Image.new("RGBA", CANVAS)


class Brush:
    """Ink props in the original illustration's coordinate system."""

    def __init__(self, image, offset=(0, 0)):
        self.draw = ImageDraw.Draw(image)
        self.offset = offset

    def point(self, p):
        return pixel((p[0] + self.offset[0], p[1] + self.offset[1]))

    def line(self, pts, color=INK, width=3):
        self.draw.line([self.point(p) for p in pts], fill=color, width=round(width * SCALE), joint="curve")

    def polygon(self, pts, fill, edge=INK, width=3):
        self.draw.polygon([self.point(p) for p in pts], fill=fill)
        if edge:
            self.line([*pts, pts[0]], edge, width)

    def oval(self, box, fill, edge=None, width=2):
        self.draw.ellipse((self.point(box[:2]), self.point(box[2:])), fill=fill, outline=edge, width=round(width * SCALE))

    def rect(self, box, radius, fill, edge=None, width=2):
        self.draw.rounded_rectangle((self.point(box[:2]), self.point(box[2:])), radius=round(radius * SCALE),
                                    fill=fill, outline=edge, width=round(width * SCALE))


def polygon_mask(points):
    mask = Image.new("L", CANVAS)
    ImageDraw.Draw(mask).polygon([pixel(p) for p in points], fill=255)
    return mask


def cut(image, mask):
    part = image.copy()
    part.putalpha(ImageChops.multiply(image.getchannel("A"), mask))
    return part


def place(image, pivot, target, angle):
    """Move a joint to its target and rotate, sampling the artwork just once."""
    x, y = pixel(pivot)
    tx, ty = pixel(target)
    a, b = cos(radians(angle)), sin(radians(angle))
    affine = (a, -b, x - a * tx + b * ty, b, a, y - b * tx - a * ty)
    return image.transform(CANVAS, Image.Transform.AFFINE, affine, Image.Resampling.BICUBIC)


def direction(a, b):
    return degrees(atan2(a[1] - b[1], b[0] - a[0]))


def blend(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


@dataclass
class Arm:
    shoulder: tuple
    elbow: tuple
    grip: tuple
    upper: Image.Image
    forearm: Image.Image
    paw: Image.Image

    def reach(self, target, bend):
        sx, sy = self.shoulder
        dx, dy = target[0] - sx, target[1] - sy
        distance = hypot(dx, dy)
        ux, uy = dx / distance, dy / distance
        upper = hypot(self.elbow[0] - sx, self.elbow[1] - sy)
        lower = hypot(self.grip[0] - self.elbow[0], self.grip[1] - self.elbow[1])
        distance = min(upper + lower - .1, max(abs(upper - lower) + .1, distance))
        grip = (sx + distance * ux, sy + distance * uy)
        along = (upper ** 2 - lower ** 2 + distance ** 2) / (2 * distance)
        cross = sqrt(max(0, upper ** 2 - along ** 2))
        elbow = (sx + along * ux - bend * cross * uy, sy + along * uy + bend * cross * ux)
        shoulder_angle = direction(self.shoulder, elbow) - direction(self.shoulder, self.elbow)
        elbow_angle = direction(elbow, grip) - direction(self.elbow, self.grip)
        return (place(self.upper, self.shoulder, self.shoulder, shoulder_angle),
                place(self.forearm, self.elbow, elbow, elbow_angle),
                place(self.paw, self.elbow, elbow, elbow_angle), grip)


def make_character():
    native = Image.open(SOURCE).convert("RGBA")
    native.putalpha(native.getchannel("A").point(lambda a: 0 if a < 18 else a))
    original = blank()
    original.alpha_composite(native.resize((native.width * SCALE, native.height * SCALE),
                                           Image.Resampling.LANCZOS), pixel((0, 0)))
    bulb_mask = polygon_mask([(87, 0), (162, 0), (162, 73), (87, 73)])
    bulb = cut(original, bulb_mask)
    art = cut(original, ImageChops.invert(bulb_mask))
    head_mask = polygon_mask([(-10, 0), (275, 0), (275, 178), (214, 177), (202, 193),
                              (189, 202), (173, 208), (153, 213), (134, 216), (113, 216),
                              (91, 215), (75, 212), (59, 208), (46, 201), (-10, 196)])
    head = cut(art, head_mask)
    body = cut(art, ImageChops.invert(head_mask))
    left_mask = polygon_mask([(-20, 205), (63, 207), (83, 213), (79, 220), (73, 229), (69, 241),
                              (67, 255), (65, 264), (61, 275), (58, 288), (54, 302), (55, 309),
                              (62, 316), (62, 323), (57, 329), (52, 339), (-20, 340)])
    right_mask = polygon_mask([(190, 208), (250, 211), (252, 313), (197, 313), (185, 309),
                               (175, 310), (167, 305), (161, 300), (159, 290), (163, 283),
                               (171, 279), (178, 279), (179, 273), (177, 265), (174, 256),
                               (176, 245), (180, 232), (185, 220)])
    left = cut(body, left_mask)
    right = cut(body, right_mask)
    torso = cut(body, ImageChops.invert(ImageChops.lighter(left_mask, right_mask)))

    # Shirt fabric, neckline and belt behind the arms in the reference pose.
    shirt = blank()
    pen = Brush(shirt)
    pen.polygon([(62, 224), (69, 211), (86, 206), (149, 203), (178, 207), (190, 216),
                 (180, 250), (180, 274), (187, 301), (176, 308), (68, 310), (57, 297),
                 (61, 271), (65, 251)], "#ede8eb")
    pen.polygon([(173, 258), (180, 257), (180, 278), (185, 296), (176, 304), (170, 296)], "#d5d0d3", None)
    pen.polygon([(154, 301), (187, 295), (188, 310), (173, 318), (152, 321)], "#435548", INK, 2)
    pen.oval((85, 194, 157, 227), "#bd7950", "#503829", 2)
    shirt.alpha_composite(torso)

    # Overlapping rounded cuts keep elbows joined throughout a gesture.
    left_upper = polygon_mask([(-20, 190), (100, 190), (100, 265), (57, 271), (53, 277),
                               (46, 281), (33, 282), (23, 277), (17, 271), (-20, 270)])
    left_lower = polygon_mask([(-20, 272), (22, 272), (25, 264), (33, 258), (45, 257),
                               (55, 261), (62, 269), (68, 274), (70, 351), (-20, 351)])
    right_lower = polygon_mask([(154, 277), (180, 277), (190, 268), (199, 259), (205, 253),
                                (216, 250), (225, 255), (231, 262), (239, 269), (240, 318), (154, 318)])
    right_upper = polygon_mask([(150, 193), (248, 193), (247, 260), (229, 262), (225, 269),
                                (217, 274), (207, 274), (198, 270), (195, 264), (185, 266), (151, 266)])
    left_paw = polygon_mask([(20, 309), (37, 309), (50, 304), (63, 311), (67, 344), (16, 344)])
    right_paw = polygon_mask([(162, 286), (169, 281), (182, 280), (191, 285), (197, 295),
                              (193, 304), (184, 311), (166, 311), (157, 300)])
    def rounded_joint(part, mask, box):
        layer = blank()
        Brush(layer).oval(box, "#c88a5f", "#654631", 2)
        layer.alpha_composite(cut(part, mask))
        return layer
    arm_left = Arm((70, 219), (42, 270), (42, 319), rounded_joint(left, left_upper, (25,256,58,283)),
                   cut(left, left_lower), cut(left, left_paw))
    arm_right = Arm((179, 216), (211, 261), (178, 294), rounded_joint(right, right_upper, (198,248,226,274)),
                    cut(right, right_lower), cut(right, right_paw))
    return shirt, head, bulb, arm_left, arm_right


def chart_board(pen, t):
    pen.rect((-6, -56, 91, 15), 7, "#38554e", INK, 3)
    pen.rect((0, -50, 85, 8), 4, "#faefda", "#8b9279", 1)
    pen.line([(11, -3), (74, -3)], "#a49d8c", 2)
    for i, (h, color) in enumerate([(12, "#97b9ab"), (22, "#68968a"), (34, TEAL)]):
        x = 17 + 18 * i
        pen.rect((x, -3-h, x+10, -4), 2, color)


def folded_diagram(pen, t):
    points = [(0, -44), (36, -51), (67, -41), (100, -49), (101, 7), (68, 15), (37, 6), (1, 14)]
    pen.polygon(points, CREAM)
    pen.polygon([(36, -50), (67, -40), (68, 13), (37, 5)], "#e8d6aa", None)
    pen.line([(36, -48), (37, 5)], "#b8a885", 1.5)
    pen.line([(67, -40), (68, 12)], "#b8a885", 1.5)
    path = [(13, -12), (29, -28), (49, -18), (65, -27), (84, -21)]
    pen.line(path, TEAL, 3)
    for x,y in (path[0],path[2],path[-1]):
        pen.oval((x-4, y-4, x+4, y+4), "#efb463", "#705536", 1)


def clapper(pen, t):
    pen.rect((-5, -43, 90, 13), 5, "#3c5654", INK, 3)
    pen.line([(6, -16), (71, -16)], "#c4d1bb", 2)
    pen.line([(6, -8), (42, -8)], "#b6c5b2", 2)
    pen.line([(54, -8), (74, -8)], "#b6c5b2", 2)
    hingex, hingey = -3, -41
    angle = radians(20*(1-t) + 2)
    def edge(x,y):
        return (hingex + x*cos(angle)+y*sin(angle), hingey-x*sin(angle)+y*cos(angle))
    pen.polygon([edge(0,-12),edge(93,-12),edge(93,0),edge(0,0)], "#ede1c2", INK, 3)
    for x in [8,32,56,80]:
        pen.polygon([edge(x,-10),edge(x+10,-10),edge(x+3,-1),edge(x-7,-1)], "#31484b", None)
    pen.oval((-5,-45,1,-39), "#e7b66d", INK, 1)


def pointer(pen, t):
    tip = (-47-6*t, -80+9*t)
    pen.line([(4, 9), tip], INK, 5)
    pen.line([(2, 7), tip], "#cfb78f", 2)
    x,y = tip
    pen.oval((x-3,y-3,x+3,y+3), "#f0c073", "#6f5133", 1)


def lens(pen, t):
    pen.line([(2, 18), (-7, -61)], INK, 10)
    pen.line([(2, 16), (-7, -62)], "#ad814e", 5)
    pen.oval((0, 13, 6, 19), "#ad814e", INK, 1.5)
    pen.oval((-42, -113, 21, -50), (161, 222, 220, 58), INK, 6)
    pen.oval((-39, -110, 18, -53), None, "#dcb877", 4)
    pen.oval((-35, -106, 14, -57), None, "#547774", 2)
    pen.line([(-30, -84), (-27, -92), (-21, -97)], "#effbfb", 2.5)


def prepare_lens_character(character):
    shirt, head, bulb, left, right = character
    # The source paw rests on the belt. Keep only its fur when lifting it to the eyepiece.
    fur = polygon_mask([(177, 278), (181, 269), (188, 262), (197, 256), (203, 252), (215, 248),
                        (230, 252), (235, 263), (231, 279), (218, 291), (199, 298), (194, 301),
                        (190, 305), (185, 307), (178, 307), (170, 304), (166, 301), (163, 299),
                        (162, 294), (160, 291), (160, 286), (162, 282), (165, 280), (169, 278), (173, 277)])
    right = replace(right, forearm=cut(right.forearm, fur), paw=cut(right.paw, fur))

    # Finish the fabric and the belt indicator revealed by the raised arm.
    shirt = shirt.copy()
    pen = Brush(shirt)
    pen.polygon([(163, 267), (175, 255), (178, 268), (181, 280), (185, 295),
                 (169, 299), (154, 299), (152, 288)], "#f7f0f1", None)
    pen.polygon([(174, 258), (177, 268), (181, 281), (185, 295), (179, 296), (176, 280)], "#ded8db", None)
    pen.line([(175, 258), (178, 271), (181, 282), (185, 295)], "#493329", 2)
    pen.line([(155, 299), (165, 298), (177, 296), (185, 295)], "#372d29", 2)
    pen.polygon([(160, 299), (169, 298), (173, 299), (176, 302), (176, 309), (174, 313),
                 (167, 315), (161, 315)], "#446052", None)
    pen.line([(159, 299), (168, 298), (173, 298), (176, 301), (177, 305), (176, 311),
              (174, 314), (168, 315)], "#25382e", 2)
    pen.line([(158, 302), (169, 301), (172, 302), (174, 304), (174, 308), (172, 310)], "#b7834f", 1.5)
    pen.oval((165, 303, 172, 310), "#2e3c2b", "#d39b4a", 2)
    return shirt, head, bulb, left, right


def stopwatch(pen, t):
    pen.rect((-10,-68,4,-58), 3, "#ccad77", INK, 2)
    pen.line([(-3,-61),(-3,-55)], INK, 3)
    pen.polygon([(13,-53),(20,-58),(24,-54),(18,-48)], TEAL)
    pen.oval((-32,-58,26,0), "#b79360", INK, 3)
    pen.oval((-27,-53,21,-5), "#fcf0d3", "#785d3d", 2)
    for i in range(8):
        a = pi*i/4
        pen.line([(-3+16*sin(a),-29-16*cos(a)),(-3+19*sin(a),-29-19*cos(a))], "#7c7b67", 2)
    a = radians(22+72*t)
    pen.line([(-3,-29),(-3+15*sin(a),-29-15*cos(a))], "#af5140", 3)
    pen.oval((-6,-32,0,-26), TEAL)


def parcel(pen, t):
    pen.polygon([(0,-36),(47,-56),(98,-38),(51,-16)], "#ebc080")
    pen.polygon([(0,-36),(51,-16),(51,26),(2,5)], "#d39c60")
    pen.polygon([(51,-16),(98,-38),(97,6),(51,26)], "#b9834f")
    pen.polygon([(3,-35),(-11,-47),(34,-65),(47,-56)], "#f6d39a")
    pen.polygon([(47,-56),(61,-69),(109,-51),(97,-38)], "#f3cf92")
    pen.polygon([(3,-35),(48,-53),(94,-38),(51,-19)], "#725044", None)
    pen.polygon([(0,-36),(51,-16),(40,-5),(-11,-25)], "#f4cc8b")
    pen.polygon([(51,-16),(98,-38),(110,-27),(63,-5)], "#e8ba7a")
    pen.line([(64,12),(81,4)], "#815e40", 2)


def notebook(pen, t):
    outline = [(-7,-41),(16,-45),(44,-36),(66,-46),(94,-48),(102,2),(76,5),(52,17),(23,8),(0,10)]
    pen.polygon(outline, "#487267", INK, 3)
    pen.polygon([(-4,-42),(17,-47),(44,-38),(50,10),(24,3),(2,5)], "#fff1d3", "#806c51", 1.5)
    pen.polygon([(44,-38),(66,-48),(92,-50),(98,-2),(75,0),(50,10)], "#f0dfbb", "#806c51", 1.5)
    for y in (-30,-23,-16):
        pen.line([(6,y),(17,y-2),(34,y+2)], "#bcad8f", 1.5)
    for y in (-31,-24,-17):
        pen.line([(56,y),(68,y-6),(84,y-8)], "#b9a384", 1.5)


def pencil(pen, t):
    pen.polygon([(-18,27),(-14,15),(16,-34),(23,-30),(-7,19)], "#e7b04c", INK, 2)
    pen.polygon([(-18,27),(-14,15),(-7,19)], "#efcfa1", INK, 1)
    pen.polygon([(-18,27),(-16,21),(-13,23)], INK, None)
    pen.line([(18,-33),(22,-30)], "#438375", 4)


def spark(pen, x, y, radius):
    pen.polygon([(x,y-radius),(x+2,y-2),(x+radius,y),(x+2,y+2),(x,y+radius),
                 (x-2,y+2),(x-radius,y),(x-2,y-2)], "#f5cf86", "#795b36", 1.4)


@dataclass(frozen=True)
class Pose:
    left: tuple
    right: tuple
    head: tuple
    prop: object = None
    grip: str = "left"
    lean: tuple = (0, 0)
    left_bend: int = 1
    right_bend: int = -1


# Targets are the two end poses of each gesture, in reference-image pixels.
REST_LEFT = ((42,319),(42,319))
REST_RIGHT = ((178,294),(178,294))
POSES = {
    "welcome": Pose(((-5,178),(-18,192)), REST_RIGHT, (-4,1), left_bend=-1),
    "numbers": Pose(((28,267),(24,260)), ((129,272),(119,260)), (2,5), chart_board, left_bend=-1),
    "diagram": Pose(((49,284),(43,279)), ((148,280),(144,275)), (-4,-7), folded_diagram),
    "video": Pose(((71,297),(71,296)), ((155,229),(161,254)), (-2,2), clapper),
    "overview": Pose(((52,310),(53,309)), ((169,232),(171,228)), (-5,-9)),
    "method": Pose(((-11,242),(-18,230)), REST_RIGHT, (4,7), pointer, left_bend=-1),
    "results": Pose(((-5,179),(-2,163)), ((246,179),(239,164)), (-3,3), left_bend=-1, right_bend=1),
    "findings": Pose(REST_LEFT, ((174,241),(171,232)), (-3,-6), lens, "right"),
    "efficiency": Pose(((-7,235),(-12,226)), ((202,267),(215,253)), (5,8), stopwatch, lean=(7,11), left_bend=-1),
    "release": Pose(((66,280),(60,275)), ((163,282),(160,276)), (-2,3), parcel),
    "cite": Pose(((54,290),(55,291)), ((134,251),(125,258)), (6,8), notebook),
}


def draw_pose(character, name, pose, t):
    shirt, head, bulb, arm_left, arm_right = character
    left = arm_left.reach(blend(*pose.left, t), pose.left_bend)
    right = arm_right.reach(blend(*pose.right, t), pose.right_bend)
    frame = blank()
    for layer in [shirt, left[0], right[0]]:
        frame.alpha_composite(layer)
    angle = pose.head[0] + (pose.head[1] - pose.head[0]) * t
    head_pivot = (124, 207)
    frame.alpha_composite(place(head, head_pivot, head_pivot, angle))
    if name == "overview":
        frame.alpha_composite(place(bulb, head_pivot, head_pivot, angle))
    for limb in [left, right]:
        frame.alpha_composite(limb[1])
    props = blank()
    if pose.prop:
        grip = left[3] if pose.grip == "left" else right[3]
        pose.prop(Brush(props, grip), t)
    if name == "cite":
        pencil(Brush(props, right[3]), t)
    if name == "results":
        pen = Brush(props)
        spark(pen, -14, 143-5*t, 7+2*t)
        spark(pen, 252, 143-6*t, 6+2*t)
    frame.alpha_composite(props)
    frame.alpha_composite(left[2])
    frame.alpha_composite(right[2])
    lean = pose.lean[0] + (pose.lean[1] - pose.lean[0]) * t
    lift = 10*t if name == "results" else 0
    if lean or lift:
        frame = place(frame, (112,342), (112,342-lift), lean)
    return frame


def make_frames(character, name, pose):
    if name == "findings":
        character = prepare_lens_character(character)
    frames = [draw_pose(character, name, pose, (1-cos(pi*i/(FRAMES-1)))/2) for i in range(FRAMES)]
    boxes = [f.getchannel("A").point(lambda a: 255 if a > 18 else 0).getbbox() for f in frames]
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    side = max(x1-x0 + 22*SCALE, y1-y0 + 18*SCALE, 349*SCALE)
    left = (x0+x1-side)//2
    bottom = y1+8*SCALE
    crop = (left, bottom-side, left+side, bottom)
    return [frame.crop(crop).resize((FRAME, FRAME), Image.Resampling.LANCZOS) for frame in frames]


def main():
    motion_dir = DEST / "gestures"
    motion_dir.mkdir(parents=True, exist_ok=True)
    character = make_character()
    for name, pose in POSES.items():
        frames = make_frames(character, name, pose)
        still = DEST / f"{name}.webp"
        frames[0].save(still, "WEBP", quality=83, method=5)
        # Play the gesture once and return to the resting pose.
        sequence = frames + frames[-2::-1]
        motion = motion_dir / still.name
        sequence[0].save(motion, "WEBP", save_all=True, append_images=sequence[1:],
                         duration=[240] + [120] * (len(sequence) - 2) + [180], loop=1,
                         background=(0, 0, 0, 0), quality=83, method=5)
        print(f"{name}: {still.stat().st_size//1024} KiB still, {motion.stat().st_size//1024} KiB gesture")


if __name__ == "__main__":
    main()
