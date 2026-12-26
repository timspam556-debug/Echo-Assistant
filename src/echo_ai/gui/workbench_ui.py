"""Shared tool pages, responsive docks and presentation styling for desktop viewers."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QComboBox,QStackedWidget,QScrollArea,QDockWidget,
    QFormLayout)


class ToolPanel(QWidget):
    """Register new tool pages without growing the main toolbar or minimum width."""
    def __init__(self,parent=None):
        super().__init__(parent)
        layout=QVBoxLayout(self);layout.setContentsMargins(8,8,8,8)
        self.navigation=QComboBox();self.stack=QStackedWidget()
        self.navigation.currentIndexChanged.connect(self.stack.setCurrentIndex)
        layout.addWidget(self.navigation);layout.addWidget(self.stack,1)

    def add_page(self,title):
        content=QWidget();layout=QVBoxLayout(content);layout.setContentsMargins(8,8,8,8)
        scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(content);scroll.setMinimumWidth(0)
        self.stack.addWidget(scroll);self.navigation.addItem(title)
        return layout


def add_tool_dock(window,panel):
    dock=QDockWidget('Инструменты',window);dock.setObjectName('toolsDock')
    dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea|Qt.DockWidgetArea.RightDockWidgetArea|Qt.DockWidgetArea.BottomDockWidgetArea)
    dock.setWidget(panel);dock.setMinimumWidth(260)
    window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea,dock)
    window.resizeDocks([dock],[330],Qt.Orientation.Horizontal)
    return dock


def adapt_dock(window):
    dock=getattr(window,'tool_dock',None)
    if dock is None or dock.isFloating() or getattr(window,'_adapting_dock',False):return
    narrow=window.width()<1050
    area=Qt.DockWidgetArea.BottomDockWidgetArea if narrow else Qt.DockWidgetArea.RightDockWidgetArea
    if window.dockWidgetArea(dock)==area:return
    window._adapting_dock=True
    visible=not dock.isHidden()
    try:
        dock.setMinimumSize(240,120 if narrow else 0)
        dock.setMaximumHeight(260 if narrow else 16777215)
        window.addDockWidget(area,dock);dock.setVisible(visible)
        window.resizeDocks([dock],[220 if narrow else 330],Qt.Orientation.Vertical if narrow else Qt.Orientation.Horizontal)
    finally:window._adapting_dock=False


def compact_form(form):
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)


def style_window(window):
    window.setStyleSheet("""
        QMainWindow, QWidget { background:#131c2a; color:#e7edf5; font-family:'Segoe UI'; font-size:10pt; }
        QTabBar#workspaceNavigation::tab { background:#233248; border:1px solid #394d66; padding:7px 14px; }
        QTabBar#workspaceNavigation::tab:selected { background:#087f82; }
        QDockWidget::title { background:#202d40; padding:7px; }
        QPushButton, QComboBox, QSpinBox, QDoubleSpinBox { background:#233248; border:1px solid #394d66; border-radius:5px; padding:6px; }
        QPushButton:hover { background:#304661; }
        QPushButton:checked, QPushButton[primary="true"] { background:#087f82; border-color:#12a6a6; color:white; }
        QPushButton:disabled, QComboBox:disabled { color:#7f8d9f; background:#1c2737; }
        QGroupBox { border:1px solid #34465d; border-radius:6px; margin-top:12px; padding:12px 8px 8px; }
        QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 5px; }
        QScrollArea, QStackedWidget { border:0; }
        QHeaderView::section { background:#233248; color:#e7edf5; border:1px solid #394d66; padding:4px; }
        QTableWidget { gridline-color:#394d66; background:#131c2a; color:#e7edf5; border:1px solid #394d66; }
        QPlainTextEdit { background:#0c1420; border:1px solid #34465d; border-radius:4px; }
        QSlider::groove:horizontal { height:5px; background:#33445b; border-radius:2px; }
        QSlider::handle:horizontal { background:#20b9b1; width:13px; margin:-5px 0; border-radius:5px; }
        QStatusBar { color:#a9b9cb; font-size:9pt; }
        QToolTip { color:#e7edf5; background:#233248; border:1px solid #4d627b; }
    """)


def model_title(path):
    name=path.parent.name
    kind=next((label for part,label in [('unet3d','3D U-Net'),('temporal','ConvLSTM'),('multiclass','4 камеры'),('binary','ЛЖ'),('experiments','Эксперимент')] if part in path.parts),'Модель')
    if len(name)>=15 and name[:8].isdigit() and name[9:15].isdigit():
        name=f'{name[6:8]}.{name[4:6]} {name[9:11]}:{name[11:13]}'
    return f'{kind} · {name} · {path.name}'
