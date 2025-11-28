import os
import cv2

from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.image import Image
from kivy.uix.filechooser import FileChooserIconView
from kivy.uix.popup import Popup
from kivy.metrics import dp
from kivy.graphics import Color, RoundedRectangle, Rectangle

from stone_ml_infer import StoneDetector  

WEIGHTS_PATH = "runs/detect/train4/weights/best.pt"

class GreenButton(Button):
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.background_normal = ""
        self.background_down = ""
        self.background_color = (0, 0, 0, 0) 
        self.color = (1, 1, 1, 1)
        self.font_size = "20sp"
        self.size_hint = (1, None)
        self.height = dp(55)

        with self.canvas.before:
            self._bg_color = Color(0.116, 0.725, 0.329, 1)  
            self._bg_rect = RoundedRectangle(
                pos=self.pos,
                size=self.size,
                radius=[18, 18, 18, 18],
            )

        self.bind(pos=self._update_rect, size=self._update_rect)

    def _update_rect(self, *args):
        self._bg_rect.pos = self.pos
        self._bg_rect.size = self.size

    def set_disabled_style(self, disabled: bool):
        if disabled:
            self._bg_color.rgba = (0.3, 0.3, 0.3, 1)
        else:
            self._bg_color.rgba = (0.116, 0.725, 0.329, 1)

class GlassPanel(BoxLayout):
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.orientation = "vertical"
        self.padding = dp(15)
        self.spacing = dp(15)

        with self.canvas.before:
            Color(0.12, 0.12, 0.12, 0.75)  
            self._bg_rect = RoundedRectangle(
                pos=self.pos,
                size=self.size,
                radius=[20, 20, 20, 20],
            )

        self.bind(pos=self._update_rect, size=self._update_rect)

    def _update_rect(self, *args):
        self._bg_rect.pos = self.pos
        self._bg_rect.size = self.size

class StoneAppLayout(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.orientation = "vertical"
        self.spacing = dp(20)
        self.padding = dp(20)

        with self.canvas.before:
            Color(0.07, 0.07, 0.07, 1)  
            self._bg_rect = Rectangle(pos=self.pos, size=self.size)

        self.bind(pos=self._update_bg, size=self._update_bg)

        self.detector = None
        self.current_image_path = None
        self.annotated_path = None

        self.title_label = Label(
            text="Stone Counter",
            size_hint=(1, 0.1),
            font_size="28sp",
            color=(1, 1, 1, 1),
        )
        self.add_widget(self.title_label)

        self.glass_panel = GlassPanel(size_hint_y=0.7)
        self.image_widget = Image(
            source="",
            allow_stretch=True,
            keep_ratio=True,
        )

        with self.image_widget.canvas.before:
            Color(1, 1, 1, 0.05)
            self._img_rect = RoundedRectangle(
                pos=self.image_widget.pos,
                size=self.image_widget.size,
                radius=[20, 20, 20, 20],
            )
        self.image_widget.bind(pos=self._update_img_rect, size=self._update_img_rect)

        self.glass_panel.add_widget(self.image_widget)
        self.add_widget(self.glass_panel)

        self.result_label = Label(
            text="Loading model...",
            size_hint=(1, 0.1),
            font_size="20sp",
            color=(0.9, 0.9, 0.9, 1),
        )
        self.add_widget(self.result_label)

        btn_box = BoxLayout(
            orientation="vertical",
            size_hint=(1, None),
            height=dp(140),
            spacing=dp(10),
        )

        self.select_btn = GreenButton(text="Select Image")
        self.select_btn.bind(on_release=self.open_file_chooser)
        btn_box.add_widget(self.select_btn)

        self.detect_btn = GreenButton(text="Count Stones")
        self.detect_btn.set_disabled_style(True)
        self.detect_btn.disabled = True
        self.detect_btn.bind(on_release=self.run_detection)
        btn_box.add_widget(self.detect_btn)

        self.add_widget(btn_box)

        self.load_model()

    def _update_bg(self, *args):
        self._bg_rect.pos = self.pos
        self._bg_rect.size = self.size

    def _update_img_rect(self, *args):
        self._img_rect.pos = self.image_widget.pos
        self._img_rect.size = self.image_widget.size

    def load_model(self):
        try:
            self.detector = StoneDetector(WEIGHTS_PATH)
            self.result_label.text = "Model loaded. Select an image."
        except Exception as e:
            self.result_label.text = f"Model load error: {e}"
            self.select_btn.disabled = True
            self.detect_btn.disabled = True
            self.select_btn.set_disabled_style(True)
            self.detect_btn.set_disabled_style(True)

    def open_file_chooser(self, instance):
        chooser = FileChooserIconView(
            path=os.getcwd(),
            filters=["*.jpg", "*.jpeg", "*.png"],
        )
        popup = Popup(
            title="Select Image",
            content=chooser,
            size_hint=(0.9, 0.9),
        )

        def on_selection(obj, selection, touch):
            if selection:
                self.current_image_path = selection[0]
                self.image_widget.source = self.current_image_path
                self.image_widget.reload()
                self.result_label.text = "Image selected. Tap 'Count Stones'."
                self.detect_btn.disabled = False
                self.detect_btn.set_disabled_style(False)
            popup.dismiss()

        chooser.bind(on_submit=on_selection)
        popup.open()

    def run_detection(self, instance):
        if not self.current_image_path or not self.detector:
            return

        self.result_label.text = "Detecting..."

        try:
            count, annotated = self.detector.count_stones(
                self.current_image_path,
                conf=0.5,
                debug=True,
            )

            os.makedirs("output", exist_ok=True)
            base = os.path.basename(self.current_image_path)
            name, ext = os.path.splitext(base)
            self.annotated_path = os.path.join("output", f"{name}_stones{ext}")

            if annotated is not None:
                cv2.imwrite(self.annotated_path, annotated)
                self.image_widget.source = self.annotated_path
                self.image_widget.reload()

            self.result_label.text = f"Detected stones: {count}"

        except Exception as e:
            self.result_label.text = f"Error during detection: {e}"

class StoneCounterApp(App):
    def build(self):
        self.title = "Stone Counter"
        return StoneAppLayout()

if __name__ == "__main__":
    StoneCounterApp().run()
