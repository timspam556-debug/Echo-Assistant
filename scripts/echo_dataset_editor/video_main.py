import sys
from PySide6.QtWidgets import QApplication
from main import Canvas
from video_editor import VideoEditor

if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = VideoEditor(Canvas)
    window.show()
    sys.exit(app.exec())
