"""Shared measurement workspace; normalization is a reversible view, not an edit."""
from dataclasses import asdict
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt,Signal
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QFormLayout,QGroupBox,QCheckBox,QSpinBox,QDoubleSpinBox,
    QLabel,QComboBox,QTabWidget,QTableWidget,QTableWidgetItem,QPushButton,QFileDialog,QMessageBox,QHeaderView)
from .measurement import Normalization,normalize_mask,measure_mask,MEASUREMENTS,measurement_document,export_measurements,checked_mask,class_labels
from .workbench_ui import compact_form
from .ui_paths import data_root


class MeasurementPanel(QWidget):
    changed=Signal()
    def __init__(self,parent=None,calibration=True):
        super().__init__(parent)
        self.raw=self.processed=None;self.rows=[];self.context={};self.host_spacing=None;self._cache_key=None
        self.specs=[];self.metric_checks={};self.calibration=calibration
        layout=QVBoxLayout(self);layout.setContentsMargins(0,0,0,0)
        self.measure_mode=QCheckBox('Режим измерений');layout.addWidget(self.measure_mode)
        self.normalization_box=QGroupBox('Нормализация масок');form=QFormLayout(self.normalization_box);compact_form(form)
        self.automatic=QCheckBox('Автоматически для каждого кадра');self.automatic.setChecked(True);form.addRow(self.automatic)
        self.largest=QCheckBox('Крупнейшая область по классам');self.largest.setToolTip('Оставить крупнейшую связную область отдельно для каждого класса.');self.largest.setChecked(True);form.addRow(self.largest)
        self.radius=QSpinBox();self.radius.setRange(0,5);self.radius.setValue(1);form.addRow('Сглаживание, px',self.radius)
        self.minimum=QSpinBox();self.minimum.setRange(0,100000);form.addRow('Минимум области, px²',self.minimum)
        self.holes=QCheckBox('Заполнить отверстия');self.holes.setChecked(True);self.holes.setToolTip('Заполняет замкнутые пустоты между сохранившимися классами после удаления островков. Открытые наружу промежутки сохраняются.');form.addRow(self.holes)
        self.preview=QComboBox();self.preview.addItems(['Обработанная маска','Исходная маска']);form.addRow('Показывать',self.preview)
        reset=QPushButton('Сбросить настройки маски');reset.clicked.connect(self.reset_normalization);form.addRow(reset)
        layout.addWidget(self.normalization_box)
        self.parameter_box=QGroupBox('Параметры измерения');self.parameter_layout=QVBoxLayout(self.parameter_box)
        for spec in MEASUREMENTS:self.add_metric(spec)
        layout.addWidget(self.parameter_box)
        self.scale_enabled=QCheckBox('Задан масштаб, мм/пиксель')
        self.sx,self.sy=QDoubleSpinBox(),QDoubleSpinBox()
        for spin in (self.sx,self.sy):spin.setRange(.000001,1000);spin.setDecimals(6);spin.setValue(1)
        if calibration:
            box=QGroupBox('Калибровка');scale=QFormLayout(box);compact_form(scale)
            scale.addRow(self.scale_enabled);scale.addRow('X, мм/px',self.sx);scale.addRow('Y, мм/px',self.sy)
            layout.addWidget(box)
        self.unit_info=QLabel('Без калибровки: px и px²');self.unit_info.setWordWrap(True);layout.addWidget(self.unit_info)
        self.table=QTableWidget();self.table.setMinimumHeight(170);self.table.setMinimumWidth(0)
        self.table.verticalHeader().hide();self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents);layout.addWidget(self.table)
        self.status=QLabel('Включите режим измерений.');self.status.setWordWrap(True);layout.addWidget(self.status)
        self.export_button=QPushButton('Экспорт измерений…');self.export_button.clicked.connect(self.export_dialog);layout.addWidget(self.export_button)
        note=QLabel('Обработка меняет только вид маски и расчёт измерений. Исходная маска сохраняется. Периметр считается по сторонам пикселей, включая отверстия.')
        note.setWordWrap(True);layout.addWidget(note)
        # Results remain above the settings, even as new parameters are registered.
        self.settings_tabs=QTabWidget();self.settings_tabs.setMinimumWidth(0)
        self.settings_tabs.addTab(self.normalization_box,'Маска');self.settings_tabs.addTab(self.parameter_box,'Параметры')
        if calibration:self.settings_tabs.addTab(box,'Масштаб')
        else:
            for control in (self.scale_enabled,self.sx,self.sy):control.setParent(self);control.hide()
        for widget in (self.normalization_box,self.parameter_box,self.unit_info,self.table,self.status,self.export_button,note):layout.removeWidget(widget)
        if calibration:layout.removeWidget(box)
        for widget in (self.unit_info,self.table,self.status,self.export_button,self.settings_tabs,note):layout.addWidget(widget)
        for control in (self.measure_mode,self.automatic,self.largest,self.holes,self.scale_enabled):control.toggled.connect(self.settings_changed)
        for control in (self.radius,self.minimum,self.sx,self.sy):control.valueChanged.connect(self.settings_changed)
        self.preview.currentIndexChanged.connect(self.settings_changed)
        self.refresh_values()

    def add_metric(self,spec):
        if spec.key in self.metric_checks:raise ValueError('Duplicate metric key')
        self.specs.append(spec);check=QCheckBox(spec.title);check.setChecked(spec.default);check.setToolTip(spec.description)
        self.metric_checks[spec.key]=check;self.parameter_layout.addWidget(check);check.toggled.connect(self.settings_changed)
        self._cache_key=None

    def options(self):
        return Normalization(self.measure_mode.isChecked() and self.automatic.isChecked(),self.largest.isChecked(),self.radius.value(),self.minimum.value(),self.holes.isChecked())

    def spacing(self):
        if not self.calibration:return self.host_spacing
        return (self.sx.value(),self.sy.value()) if self.scale_enabled.isChecked() else None

    def source_spacing(self,spacing):
        for control in (self.scale_enabled,self.sx,self.sy):control.blockSignals(True)
        self.scale_enabled.setChecked(spacing is not None)
        self.sx.setValue(spacing[0] if spacing else 1);self.sy.setValue(spacing[1] if spacing else 1)
        for control in (self.scale_enabled,self.sx,self.sy):control.blockSignals(False)
        self._cache_key=None

    def set_input(self,mask,spacing=None,context=None):
        self.context=dict(context or {});self.host_spacing=tuple(spacing) if spacing is not None else None
        if mask is None:
            self.raw=self.processed=None;self._cache_key=None
        elif self.raw is None or not np.array_equal(self.raw,mask):
            self.raw=checked_mask(mask);self.raw.setflags(write=False);self._cache_key=None
        self.refresh_values()
        return self.display_mask()

    def display_mask(self):
        if not self.measure_mode.isChecked() or self.raw is None:return None
        return self.processed if self.preview.currentIndex()==0 else self.raw

    def settings_changed(self,*args):
        self.refresh_values();self.changed.emit()

    def reset_normalization(self):
        for control in (self.automatic,self.largest,self.radius,self.minimum,self.holes,self.preview):control.blockSignals(True)
        self.automatic.setChecked(True);self.largest.setChecked(True);self.radius.setValue(1);self.minimum.setValue(0);self.holes.setChecked(True);self.preview.setCurrentIndex(0)
        for control in (self.automatic,self.largest,self.radius,self.minimum,self.holes,self.preview):control.blockSignals(False)
        self.settings_changed()

    def refresh_values(self):
        active=self.measure_mode.isChecked();self.normalization_box.setEnabled(active);self.parameter_box.setEnabled(active)
        self.sx.setEnabled(self.scale_enabled.isChecked());self.sy.setEnabled(self.scale_enabled.isChecked())
        spacing=self.spacing();unit='мм' if spacing else 'px'
        self.unit_info.setText(f'Масштаб X={spacing[0]:.6g}, Y={spacing[1]:.6g} мм/px' if spacing else 'Без калибровки: px и px²')
        selected=[s for s in self.specs if self.metric_checks[s.key].isChecked()]
        self.export_button.setEnabled(active and self.raw is not None and bool(selected))
        if not active or self.raw is None:
            self.table.setRowCount(0);self.table.setColumnCount(0);self.rows=[];self._cache_key=None
            self.status.setText('Включите режим измерений.' if not active else 'Нет маски. Обработайте кадр или откройте файл с разметкой.');return
        key=(self.options(),spacing,tuple(s.key for s in self.specs),tuple(class_labels(self.context.get("model")).items()))
        if key!=self._cache_key:
            self.processed=normalize_mask(self.raw,self.options());self.processed.setflags(write=False)
            self.rows=measure_mask(self.processed,spacing,self.specs,self.context.get("model"));self._cache_key=key
        headers=['Класс']+[s.title+('\n'+unit+('²' if s.power==2 else '') if s.power else '') for s in selected]
        self.table.setColumnCount(len(headers));self.table.setHorizontalHeaderLabels(headers);self.table.setRowCount(len(self.rows))
        for n,row in enumerate(self.rows):
            self.table.setItem(n,0,QTableWidgetItem(row['label']))
            for col,spec in enumerate(selected,1):
                item=QTableWidgetItem(str(int(row[spec.key])) if spec.power==0 else f'{row[spec.key]:.2f}')
                item.setToolTip(spec.description);self.table.setItem(n,col,item)
        changed=int(np.count_nonzero(self.raw!=self.processed));absent=[r['label'] for r in self.rows if not r['present']]
        kind='нормализованной' if self.options().enabled else 'исходной'
        note=f'Расчёт по {kind} маске. Изменено пикселей: {changed}.'
        if self.preview.currentIndex()==1 and self.options().enabled:note+=' На экране исходная маска.'
        if absent:note+=' Нет выделений: '+', '.join(absent)+'.'
        self.status.setText(note)

    def document(self):
        if not self.measure_mode.isChecked() or self.raw is None:raise ValueError('Нет измерений для экспорта')
        selected=[s for s in self.specs if self.metric_checks[s.key].isChecked()]
        return measurement_document(self.raw,self.processed,self.options(),self.spacing(),self.context,selected)

    def export_dialog(self):
        if not self.export_button.isEnabled():return
        name,kind=QFileDialog.getSaveFileName(self,'Экспорт измерений',str(data_root()/f'measurements_frame_{self.context.get("frame_index",0)}.csv'),'CSV (*.csv);;JSON (*.json)')
        if not name:return
        path=Path(name)
        if not path.suffix:path=path.with_suffix('.json' if kind.startswith('JSON') else '.csv')
        try:export_measurements(path,self.document())
        except Exception as exc:QMessageBox.warning(self,'Измерения',str(exc));return
        self.status.setText(f'Измерения сохранены: {path}')
