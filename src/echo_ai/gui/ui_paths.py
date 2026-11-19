"""Remember data locations independently from the code/model repository."""
import os
from pathlib import Path
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog


def settings():
    override=os.environ.get('ECHO_AI_GUI_SETTINGS')
    return QSettings(override,QSettings.Format.IniFormat) if override else QSettings('EchoAI','Desktop')


def data_root():
    saved=settings().value('data/root','')
    if saved and Path(saved).is_dir():return Path(saved)
    for name in ['Echo Ai','echo_ai','Echo_AI']:
        candidate=Path.home()/name
        if candidate.is_dir():return candidate
    return Path.home()


def data_start():
    path=Path(settings().value('data/last_open',str(data_root())))
    return path if path.is_dir() else data_root()


def remember_source(path):
    path=Path(path);folder=path if path.is_dir() else path.parent
    if folder.is_dir():
        prefs=settings();prefs.setValue('data/last_open',str(folder));prefs.sync()


def choose_data_root(parent):
    name=QFileDialog.getExistingDirectory(parent,'Папка данных Echo AI',str(data_root()))
    if not name:return None
    prefs=settings();prefs.setValue('data/root',name);prefs.setValue('data/last_open',name);prefs.sync()
    return Path(name)
