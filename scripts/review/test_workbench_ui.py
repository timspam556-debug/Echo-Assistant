import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import sys,tempfile,unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from PySide6.QtWidgets import QApplication,QFileDialog,QLabel
from PySide6.QtCore import Qt
from echo_ai.gui.window import Window
from echo_ai.gui.sequence_viewer import SequenceViewer
from echo_ai.gui.ui_paths import data_root,data_start,choose_data_root,remember_source


class WorkbenchRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.environment=patch.dict(os.environ,{'ECHO_AI_GUI_SETTINGS':str(self.root/'prefs.ini')});self.environment.start()

    def tearDown(self):self.environment.stop();self.temp.cleanup()

    def test_data_folder_is_independent_from_repository_and_can_be_changed(self):
        home=self.root/'home';home.mkdir();default=home/'Echo Ai';default.mkdir()
        chosen=self.root/'other_data';chosen.mkdir();repo=self.root/'repo';repo.mkdir()
        with patch('echo_ai.gui.ui_paths.Path.home',return_value=home):
            self.assertEqual(data_root(),default);self.assertEqual(data_start(),default)
            window=Window(repo)
            try:
                with patch.object(QFileDialog,'getOpenFileName',return_value=('','')) as dialog:window.open_file()
                self.assertEqual(dialog.call_args.args[2],str(default))
                with patch.object(QFileDialog,'getExistingDirectory',return_value=str(chosen)):window.choose_data_folder()
                self.assertEqual(data_root(),chosen);self.assertEqual(window.root,repo)
                with patch.object(QFileDialog,'getOpenFileName',return_value=('','')) as dialog:window.open_file()
                self.assertEqual(dialog.call_args.args[2],str(chosen))
                sub=chosen/'dataset';sub.mkdir();remember_source(sub/'clip.avi')
                self.assertEqual(data_start(),sub)
                with patch.object(QFileDialog,'getExistingDirectory',return_value=''):self.assertIsNone(choose_data_root(window))
                self.assertEqual(data_root(),chosen)
            finally:window.close()

    def test_tool_pages_reflow_without_losing_edits_or_settings(self):
        window=Window(self.root)
        try:
            window.show();window.resize(1280,800);self.app.processEvents()
            self.assertEqual(window.dockWidgetArea(window.tool_dock),Qt.DockWidgetArea.RightDockWidgetArea)
            window.brush.setValue(17);window.cosmetic_radius.setValue(3)
            page=window.side_tools.add_page('Новый инструмент');page.addWidget(QLabel('Будущий модуль'))
            self.assertEqual(window.side_tools.navigation.count(),6)
            window.resize(780,720)
            for _ in range(3):self.app.processEvents()
            self.assertEqual(window.width(),780)
            self.assertEqual(window.dockWidgetArea(window.tool_dock),Qt.DockWidgetArea.BottomDockWidgetArea)
            window.tool_dock.hide();self.app.processEvents();self.assertFalse(window.tools_button.isChecked())
            window.tool_dock.show();window.resize(1280,800);self.app.processEvents()
            self.assertEqual(window.brush.value(),17);self.assertEqual(window.cosmetic_radius.value(),3)
            self.assertEqual(window.dockWidgetArea(window.tool_dock),Qt.DockWidgetArea.RightDockWidgetArea)
        finally:window.close();self.app.processEvents()


if __name__=='__main__':unittest.main()
