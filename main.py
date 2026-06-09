"""
Wasserstein Distance vs KL Divergence — A Visual Explainer
==========================================================
Why Earth Mover's Distance is a better training signal for GANs.

Run:  manim -pqh main.py  (renders all scenes in high quality)
      manim -pql main.py  (low quality preview)

Individual scenes:
      manim -pqh main.py TitleScene
      manim -pqh main.py KLDivergenceScene
      manim -pqh main.py KLFailureScene
      manim -pqh main.py WassersteinIntroScene
      manim -pqh main.py EarthMoverScene
      manim -pqh main.py ComparisonScene
      manim -pqh main.py GANTrainingScene
      manim -pqh main.py OutroScene
"""

from manim import *
import numpy as np

# ── Color Palette ──────────────────────────────────────────────
REAL_COLOR = BLUE_C
GEN_COLOR = RED_C
WASS_COLOR = GREEN_C
BG_COLOR = "#0f0f0f"
ACCENT = YELLOW_C


# ── Helpers ────────────────────────────────────────────────────
def gaussian(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def make_dist_curve(axes, mu, sigma, color, fill_opacity=0.3):
    curve = axes.plot(lambda x: gaussian(x, mu, sigma), color=color)
    area = axes.get_area(curve, color=color, opacity=fill_opacity)
    return VGroup(curve, area)


# ══════════════════════════════════════════════════════════════
# Scene 1: Title
# ══════════════════════════════════════════════════════════════
class TitleScene(Scene):
    def construct(self):
        self.camera.background_color = BG_COLOR

        title = Text(
            "Wasserstein Distance\nvs\nKL Divergence",
            font_size=56,
            line_spacing=1.4,
        ).set_color_by_gradient(WASS_COLOR, REAL_COLOR)

        subtitle = Text(
            "Why Earth Mover's Distance is a better\ntraining signal for GANs",
            font_size=28,
            color=GREY_B,
        ).next_to(title, DOWN, buff=0.8)

        self.play(Write(title, run_time=2))
        self.play(FadeIn(subtitle, shift=UP * 0.3))
        self.wait(2)
        self.play(FadeOut(title, subtitle))


# ══════════════════════════════════════════════════════════════
# Scene 2: What is KL Divergence?
# ══════════════════════════════════════════════════════════════
class KLDivergenceScene(Scene):
    def construct(self):
        self.camera.background_color = BG_COLOR

        # Title
        header = Text("KL Divergence", font_size=44, color=ACCENT)
        header.to_edge(UP, buff=0.5)
        self.play(Write(header))

        # Formula
        formula = MathTex(
            r"D_{KL}(P \| Q) = \sum_{x} P(x) \log \frac{P(x)}{Q(x)}",
            font_size=38,
        ).next_to(header, DOWN, buff=0.6)
        self.play(Write(formula))
        self.wait(1)

        # Axes
        axes = Axes(
            x_range=[-4, 4, 1],
            y_range=[0, 0.55, 0.1],
            x_length=8,
            y_length=3.5,
            axis_config={"color": GREY_B, "include_numbers": False},
        ).shift(DOWN * 0.8)

        p_label = Text("P (real)", font_size=22, color=REAL_COLOR)
        q_label = Text("Q (model)", font_size=22, color=GEN_COLOR)

        # Overlapping distributions
        p_curve = make_dist_curve(axes, 0, 1, REAL_COLOR)
        q_curve = make_dist_curve(axes, 1.5, 1, GEN_COLOR)

        p_label.next_to(axes.c2p(0, 0.42), UP, buff=0.15)
        q_label.next_to(axes.c2p(1.5, 0.42), UP, buff=0.15)

        self.play(Create(axes), run_time=1)
        self.play(
            FadeIn(p_curve), Write(p_label),
            FadeIn(q_curve), Write(q_label),
        )
        self.wait(1)

        # Annotate: KL measures "surprise"
        note = Text(
            "Measures how much Q surprises\nsomeone expecting P",
            font_size=22,
            color=GREY_A,
        ).to_edge(DOWN, buff=0.4)
        self.play(FadeIn(note, shift=UP * 0.2))
        self.wait(1.5)

        # Animate Q sliding toward P
        info_text = MathTex(r"\text{As } Q \to P, \quad D_{KL} \to 0 \;\; \checkmark", font_size=32, color=WASS_COLOR)
        info_text.to_edge(DOWN, buff=0.4)

        q_mu = ValueTracker(1.5)

        def update_q(mob):
            mu = q_mu.get_value()
            new_curve = make_dist_curve(axes, mu, 1, GEN_COLOR)
            mob.become(new_curve)

        q_curve.add_updater(update_q)

        def update_q_label(mob):
            mu = q_mu.get_value()
            mob.move_to(axes.c2p(mu, 0.42) + UP * 0.15)

        q_label.add_updater(update_q_label)

        self.play(
            q_mu.animate.set_value(0),
            ReplacementTransform(note, info_text),
            run_time=3,
        )
        self.wait(1.5)

        q_curve.remove_updater(update_q)
        q_label.remove_updater(update_q_label)
        self.play(FadeOut(Group(*self.mobjects)))


# ══════════════════════════════════════════════════════════════
# Scene 3: KL Divergence Breaks Down
# ══════════════════════════════════════════════════════════════
class KLFailureScene(Scene):
    def construct(self):
        self.camera.background_color = BG_COLOR

        header = Text("When KL Divergence Fails", font_size=44, color=RED_B)
        header.to_edge(UP, buff=0.5)
        self.play(Write(header))

        axes = Axes(
            x_range=[-5, 5, 1],
            y_range=[0, 0.55, 0.1],
            x_length=9,
            y_length=3.5,
            axis_config={"color": GREY_B, "include_numbers": False},
        ).shift(DOWN * 0.5)

        # Non-overlapping distributions
        p_curve = make_dist_curve(axes, -2, 0.5, REAL_COLOR)
        q_curve = make_dist_curve(axes, 2, 0.5, GEN_COLOR)

        p_label = Text("P (real)", font_size=22, color=REAL_COLOR)
        p_label.next_to(axes.c2p(-2, 0.45), UP + LEFT, buff=0.1)
        q_label = Text("Q (model)", font_size=22, color=GEN_COLOR)
        q_label.next_to(axes.c2p(2, 0.45), UP + RIGHT, buff=0.1)

        self.play(Create(axes))
        self.play(
            FadeIn(p_curve), Write(p_label),
            FadeIn(q_curve), Write(q_label),
        )
        self.wait(1)

        # Gap annotation
        gap_arrow = DoubleArrow(
            axes.c2p(-1.2, 0.25), axes.c2p(1.2, 0.25),
            color=YELLOW, buff=0,
            stroke_width=3,
        )
        gap_text = Text("No overlap!", font_size=22, color=YELLOW)
        gap_text.next_to(gap_arrow, UP, buff=0.15)
        self.play(Create(gap_arrow), Write(gap_text))
        self.wait(1)

        # Show KL = ∞
        kl_eq = MathTex(
            r"D_{KL}(P \| Q) = \infty",
            font_size=44, color=RED,
        ).to_edge(DOWN, buff=0.6)

        explanation = Text(
            "When Q(x)=0 where P(x)>0,  log(P/0) blows up",
            font_size=20, color=GREY_A,
        ).next_to(kl_eq, DOWN, buff=0.25)

        self.play(Write(kl_eq))
        self.play(FadeIn(explanation))
        self.wait(1.5)

        # Show: moving Q closer but still not overlapping → still ∞
        problem = Text(
            "No gradient signal! Q doesn't know\nwhich direction to move.",
            font_size=24,
            color=RED_B,
        )
        problem.to_edge(DOWN, buff=0.5)

        q_mu = ValueTracker(2)

        def update_q(mob):
            mu = q_mu.get_value()
            new_curve = make_dist_curve(axes, mu, 0.5, GEN_COLOR)
            mob.become(new_curve)

        q_curve.add_updater(update_q)

        # Move Q slightly closer — KL still ∞
        self.play(
            q_mu.animate.set_value(1.5),
            run_time=1.5,
        )

        still_inf = MathTex(
            r"D_{KL} = \infty \text{  (still!)}",
            font_size=38, color=RED,
        ).to_edge(DOWN, buff=0.6)

        self.play(
            ReplacementTransform(kl_eq, still_inf),
            FadeOut(explanation),
        )
        self.wait(1)

        self.play(
            ReplacementTransform(still_inf, problem),
        )
        self.wait(2)

        q_curve.remove_updater(update_q)
        self.play(FadeOut(Group(*self.mobjects)))


# ══════════════════════════════════════════════════════════════
# Scene 4: Introducing Wasserstein (Earth Mover's) Distance
# ══════════════════════════════════════════════════════════════
class WassersteinIntroScene(Scene):
    def construct(self):
        self.camera.background_color = BG_COLOR

        header = Text("Wasserstein Distance", font_size=44, color=WASS_COLOR)
        header.to_edge(UP, buff=0.5)
        self.play(Write(header))

        subtitle = Text(
            '(a.k.a. "Earth Mover\'s Distance")',
            font_size=26, color=GREY_B,
        ).next_to(header, DOWN, buff=0.3)
        self.play(FadeIn(subtitle))

        formula = MathTex(
            r"W(P, Q) = \inf_{\gamma \in \Pi(P,Q)}"
            r"\mathbb{E}_{(x,y) \sim \gamma} [\|x - y\|]",
            font_size=34,
        ).next_to(subtitle, DOWN, buff=0.6)
        self.play(Write(formula))
        self.wait(1)

        # Intuition text
        intuition = Text(
            "Minimum cost to transform one\npile of dirt into another",
            font_size=26, color=GREY_A,
        ).next_to(formula, DOWN, buff=0.6)
        self.play(FadeIn(intuition, shift=UP * 0.2))
        self.wait(2)

        self.play(FadeOut(Group(*self.mobjects)))


# ══════════════════════════════════════════════════════════════
# Scene 5: Earth Mover's Metaphor — Dirt Moving Animation
# ══════════════════════════════════════════════════════════════
class EarthMoverScene(Scene):
    def construct(self):
        self.camera.background_color = BG_COLOR

        header = Text("The Dirt-Moving Metaphor", font_size=40, color=WASS_COLOR)
        header.to_edge(UP, buff=0.5)
        self.play(Write(header))

        # Create two "piles" as bar charts
        left_x = -3
        right_x = 3
        pile_width = 1.5
        pile_height = 2

        # Source pile (P)
        source_bars = VGroup()
        n_bars = 6
        bar_w = pile_width / n_bars
        heights = [0.4, 0.8, 1.5, 2.0, 1.2, 0.5]
        for i, h in enumerate(heights):
            bar = Rectangle(
                width=bar_w * 0.85, height=h,
                fill_color=REAL_COLOR, fill_opacity=0.8,
                stroke_color=REAL_COLOR, stroke_width=1,
            )
            bar.move_to(
                [left_x - pile_width / 2 + bar_w * (i + 0.5), -1.5 + h / 2, 0]
            )
            source_bars.add(bar)

        # Target pile (Q) — different shape
        target_bars = VGroup()
        t_heights = [0.6, 1.3, 2.0, 1.8, 0.7, 0.3]
        for i, h in enumerate(t_heights):
            bar = Rectangle(
                width=bar_w * 0.85, height=h,
                fill_color=GEN_COLOR, fill_opacity=0.3,
                stroke_color=GEN_COLOR, stroke_width=2,
                stroke_opacity=0.6,
            )
            bar.move_to(
                [right_x - pile_width / 2 + bar_w * (i + 0.5), -1.5 + h / 2, 0]
            )
            target_bars.add(bar)

        p_text = Text("P (source)", font_size=22, color=REAL_COLOR)
        p_text.next_to(source_bars, DOWN, buff=0.3)
        q_text = Text("Q (target)", font_size=22, color=GEN_COLOR)
        q_text.next_to(target_bars, DOWN, buff=0.3)

        ground = Line([-5, -1.5, 0], [5, -1.5, 0], color=GREY_B, stroke_width=1)

        self.play(
            Create(ground),
            LaggedStart(*[GrowFromEdge(b, DOWN) for b in source_bars], lag_ratio=0.1),
            LaggedStart(*[GrowFromEdge(b, DOWN) for b in target_bars], lag_ratio=0.1),
            Write(p_text), Write(q_text),
        )
        self.wait(1)

        # Show dirt particles moving
        particles = VGroup()
        arrows = VGroup()
        n_particles = 12
        np.random.seed(42)
        for _ in range(n_particles):
            src_i = np.random.randint(0, n_bars)
            src_bar = source_bars[src_i]
            start = src_bar.get_top() + UP * 0.1 + np.random.uniform(-0.1, 0.1) * RIGHT

            tgt_i = np.random.randint(0, n_bars)
            tgt_bar = target_bars[tgt_i]
            end = tgt_bar.get_top() + UP * 0.1 + np.random.uniform(-0.1, 0.1) * RIGHT

            dot = Dot(start, radius=0.06, color=YELLOW)
            particles.add(dot)

            arrow = CurvedArrow(
                start, end,
                color=YELLOW_A,
                stroke_width=1.5,
                stroke_opacity=0.5,
                angle=TAU / 5,
            )
            arrows.add(arrow)

        self.play(LaggedStart(*[FadeIn(d) for d in particles], lag_ratio=0.05))
        self.wait(0.5)

        # Animate particles moving along arrows
        self.play(
            LaggedStart(*[Create(a) for a in arrows], lag_ratio=0.05),
            run_time=2,
        )

        anims = []
        for dot, arrow in zip(particles, arrows):
            anims.append(MoveAlongPath(dot, arrow, run_time=2))
        self.play(LaggedStart(*anims, lag_ratio=0.05))
        self.wait(0.5)

        # Cost annotation
        cost_text = Text(
            "Wasserstein = minimum total distance\nto move all the dirt",
            font_size=24, color=WASS_COLOR,
        ).to_edge(DOWN, buff=0.4)

        dist_formula = MathTex(
            r"W = \sum (\text{amount}_i \times \text{distance}_i)",
            font_size=30,
        ).next_to(cost_text, UP, buff=0.3)

        self.play(Write(cost_text), Write(dist_formula))
        self.wait(2.5)
        self.play(FadeOut(Group(*self.mobjects)))


# ══════════════════════════════════════════════════════════════
# Scene 6: Side-by-Side Comparison
# ══════════════════════════════════════════════════════════════
class ComparisonScene(Scene):
    def construct(self):
        self.camera.background_color = BG_COLOR

        header = Text("KL vs Wasserstein: The Key Difference", font_size=38, color=ACCENT)
        header.to_edge(UP, buff=0.4)
        self.play(Write(header))

        # Two side-by-side axes
        axes_kl = Axes(
            x_range=[-4, 4, 1], y_range=[0, 0.6, 0.1],
            x_length=5, y_length=2.5,
            axis_config={"color": GREY_B, "include_numbers": False},
        ).shift(LEFT * 3.2 + DOWN * 0.3)

        axes_w = Axes(
            x_range=[-4, 4, 1], y_range=[0, 0.6, 0.1],
            x_length=5, y_length=2.5,
            axis_config={"color": GREY_B, "include_numbers": False},
        ).shift(RIGHT * 3.2 + DOWN * 0.3)

        kl_title = Text("KL Divergence", font_size=24, color=RED_B)
        kl_title.next_to(axes_kl, UP, buff=0.25)
        w_title = Text("Wasserstein Distance", font_size=24, color=WASS_COLOR)
        w_title.next_to(axes_w, UP, buff=0.25)

        sep = DashedLine(UP * 2.5, DOWN * 2.5, color=GREY_C, stroke_width=1)

        self.play(
            Create(axes_kl), Create(axes_w),
            Write(kl_title), Write(w_title),
            Create(sep),
        )

        # P fixed on both
        p_kl = make_dist_curve(axes_kl, -1.5, 0.5, REAL_COLOR)
        p_w = make_dist_curve(axes_w, -1.5, 0.5, REAL_COLOR)

        # Q starts far away
        q_mu = ValueTracker(2)

        q_kl = make_dist_curve(axes_kl, 2, 0.5, GEN_COLOR)
        q_w = make_dist_curve(axes_w, 2, 0.5, GEN_COLOR)

        def update_q_kl(mob):
            mu = q_mu.get_value()
            mob.become(make_dist_curve(axes_kl, mu, 0.5, GEN_COLOR))

        def update_q_w(mob):
            mu = q_mu.get_value()
            mob.become(make_dist_curve(axes_w, mu, 0.5, GEN_COLOR))

        q_kl.add_updater(update_q_kl)
        q_w.add_updater(update_q_w)

        self.play(
            FadeIn(p_kl), FadeIn(p_w),
            FadeIn(q_kl), FadeIn(q_w),
        )

        # KL and W value trackers
        kl_val = always_redraw(lambda: MathTex(
            r"D_{KL} = \infty" if abs(q_mu.get_value() - (-1.5)) > 1.2
            else r"D_{KL} = " + f"{max(0, abs(q_mu.get_value() - (-1.5)) * 2):.1f}",
            font_size=28,
            color=RED_B,
        ).next_to(axes_kl, DOWN, buff=0.3))

        w_val = always_redraw(lambda: MathTex(
            r"W = " + f"{abs(q_mu.get_value() - (-1.5)):.2f}",
            font_size=28,
            color=WASS_COLOR,
        ).next_to(axes_w, DOWN, buff=0.3))

        self.play(Write(kl_val), Write(w_val))
        self.wait(1)

        # Animate Q moving from far to close
        # Phase 1: Non-overlapping — KL stuck at ∞, W decreases smoothly
        self.play(q_mu.animate.set_value(0.5), run_time=3, rate_func=linear)
        self.wait(1)

        # Phase 2: Starting to overlap — KL drops, W continues smooth
        self.play(q_mu.animate.set_value(-0.5), run_time=2, rate_func=linear)
        self.wait(1)

        # Phase 3: Close to matching
        self.play(q_mu.animate.set_value(-1.5), run_time=2, rate_func=smooth)
        self.wait(1)

        # Key insight box
        insight = VGroup(
            Text("Key insight:", font_size=22, color=ACCENT),
            Text(
                "Wasserstein gives a smooth gradient\neven when distributions don't overlap!",
                font_size=20, color=WHITE,
            ),
        ).arrange(DOWN, buff=0.15).to_edge(DOWN, buff=0.3)

        box = SurroundingRectangle(
            insight, color=WASS_COLOR, buff=0.2, corner_radius=0.1
        )
        self.play(Create(box), FadeIn(insight))
        self.wait(3)

        q_kl.remove_updater(update_q_kl)
        q_w.remove_updater(update_q_w)
        self.play(FadeOut(Group(*self.mobjects)))


# ══════════════════════════════════════════════════════════════
# Scene 7: GAN Training Comparison
# ══════════════════════════════════════════════════════════════
class GANTrainingScene(Scene):
    def construct(self):
        self.camera.background_color = BG_COLOR

        header = Text("GAN Training: Vanilla vs WGAN", font_size=38, color=ACCENT)
        header.to_edge(UP, buff=0.4)
        self.play(Write(header))

        # Left: Vanilla GAN (KL-based) — gradient vanishes
        # Right: WGAN (Wasserstein) — smooth convergence

        axes_v = Axes(
            x_range=[0, 10, 2], y_range=[0, 5, 1],
            x_length=4.5, y_length=3,
            axis_config={"color": GREY_B, "include_numbers": False},
        ).shift(LEFT * 3.2 + DOWN * 0.3)

        axes_w = Axes(
            x_range=[0, 10, 2], y_range=[0, 5, 1],
            x_length=4.5, y_length=3,
            axis_config={"color": GREY_B, "include_numbers": False},
        ).shift(RIGHT * 3.2 + DOWN * 0.3)

        v_title = Text("Vanilla GAN Loss", font_size=22, color=RED_B)
        v_title.next_to(axes_v, UP, buff=0.2)
        w_title = Text("WGAN (Wasserstein) Loss", font_size=22, color=WASS_COLOR)
        w_title.next_to(axes_w, UP, buff=0.2)

        x_label_v = Text("Epoch", font_size=16, color=GREY_B).next_to(axes_v, DOWN, buff=0.1)
        x_label_w = Text("Epoch", font_size=16, color=GREY_B).next_to(axes_w, DOWN, buff=0.1)

        sep = DashedLine(UP * 2.5, DOWN * 2.5, color=GREY_C, stroke_width=1)

        self.play(
            Create(axes_v), Create(axes_w),
            Write(v_title), Write(w_title),
            Write(x_label_v), Write(x_label_w),
            Create(sep),
        )

        # Vanilla GAN: erratic loss that plateaus (gradient vanishing)
        np.random.seed(42)
        vanilla_points = []
        val = 4.0
        for i in range(50):
            t = i / 50 * 10
            # Chaotic, doesn't really converge
            val = val + np.random.normal(0, 0.4) - 0.01
            val = np.clip(val, 0.5, 4.8)
            vanilla_points.append([t, val])

        vanilla_line = VMobject(color=RED_B, stroke_width=2)
        vanilla_line.set_points_smoothly(
            [axes_v.c2p(p[0], p[1]) for p in vanilla_points]
        )

        # WGAN: smooth decreasing loss
        wgan_points = []
        for i in range(50):
            t = i / 50 * 10
            val = 4.0 * np.exp(-0.3 * t) + 0.2 + np.random.normal(0, 0.08)
            val = max(val, 0.15)
            wgan_points.append([t, val])

        wgan_line = VMobject(color=WASS_COLOR, stroke_width=2)
        wgan_line.set_points_smoothly(
            [axes_w.c2p(p[0], p[1]) for p in wgan_points]
        )

        self.play(
            Create(vanilla_line, run_time=3),
            Create(wgan_line, run_time=3),
        )
        self.wait(1)

        # Annotations
        v_note = Text(
            "Erratic — generator gets\nno useful gradient signal",
            font_size=18, color=RED_B,
        ).next_to(axes_v, DOWN, buff=0.5)

        w_note = Text(
            "Smooth convergence —\nmeaningful gradients throughout",
            font_size=18, color=WASS_COLOR,
        ).next_to(axes_w, DOWN, buff=0.5)

        self.play(FadeIn(v_note), FadeIn(w_note))
        self.wait(2)

        # Summary bullets
        self.play(FadeOut(Group(*self.mobjects)))

        summary_header = Text("Why WGAN Works Better", font_size=40, color=WASS_COLOR)
        summary_header.to_edge(UP, buff=0.7)

        def make_cross_bullet(text_str, color=RED_B):
            s = 0.12  # half-size of the X
            cross = VGroup(
                Line(UP * s + LEFT * s, DOWN * s + RIGHT * s, stroke_width=3.5, color=color),
                Line(UP * s + RIGHT * s, DOWN * s + LEFT * s, stroke_width=3.5, color=color),
            )
            # Circle behind the X for visual clarity
            ring = Circle(radius=s * 1.3, stroke_width=2, color=color, fill_opacity=0)
            icon = VGroup(ring, cross)
            label = Text(text_str, font_size=24, color=color)
            row = VGroup(icon, label).arrange(RIGHT, buff=0.3)
            return row

        def make_check_bullet(text_str, color=WASS_COLOR):
            s = 0.12
            check = VMobject(stroke_width=3.5, color=color)
            check.set_points_as_corners([
                LEFT * s * 0.6 + UP * 0.01,
                DOWN * s * 0.7,
                RIGHT * s * 1.2 + UP * s * 1.4,
            ])
            ring = Circle(radius=s * 1.3, stroke_width=2, color=color, fill_opacity=0)
            icon = VGroup(ring, check)
            label = Text(text_str, font_size=24, color=color)
            row = VGroup(icon, label).arrange(RIGHT, buff=0.3)
            return row

        bad_1 = make_cross_bullet("KL divergence is infinite when distributions don't overlap")
        bad_2 = make_cross_bullet("No gradient -- Generator is stuck")
        spacer = Dot(radius=0, fill_opacity=0).scale(0.01)  # invisible spacer
        good_1 = make_check_bullet("Wasserstein distance is always finite and smooth")
        good_2 = make_check_bullet("Gradient points toward the real distribution")
        good_3 = make_check_bullet("Loss correlates with sample quality")

        bullets = VGroup(bad_1, bad_2, spacer, good_1, good_2, good_3)
        bullets.arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        bullets.next_to(summary_header, DOWN, buff=0.6)

        self.play(Write(summary_header))
        for bullet in [bad_1, bad_2, spacer, good_1, good_2, good_3]:
            if bullet is spacer:
                self.wait(0.3)
            else:
                self.play(FadeIn(bullet, shift=RIGHT * 0.3), run_time=0.6)
        self.wait(3)
        self.play(FadeOut(Group(*self.mobjects)))


# ══════════════════════════════════════════════════════════════
# Scene 8: Outro
# ══════════════════════════════════════════════════════════════
class OutroScene(Scene):
    def construct(self):
        self.camera.background_color = BG_COLOR

        text = Text(
            "The Wasserstein distance\ngave GANs the gradient signal\nthey needed to learn.",
            font_size=36,
            line_spacing=1.4,
            color=WHITE,
        )

        ref = Text(
            'Arjovsky et al., "Wasserstein GAN" (2017)',
            font_size=22,
            color=GREY_B,
        ).next_to(text, DOWN, buff=1)

        self.play(Write(text, run_time=2.5))
        self.play(FadeIn(ref, shift=UP * 0.2))
        self.wait(3)
        self.play(FadeOut(text, ref))
