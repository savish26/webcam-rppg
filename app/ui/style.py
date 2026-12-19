STYLE = """
QWidget {color: #ecf7fa; font: 10pt 'Segoe UI';}
QMessageBox,
QWidget#root, QScrollArea, QScrollArea > QWidget > QWidget {background: #0b141a; border: none;}
QFrame#card {background: #132129; border: 1px solid #233740; border-radius: 17px;}
QLabel {background:transparent;}
QLabel#brand {font: 700 17pt 'Segoe UI';}
QLabel#eyebrow {font: 700 9pt 'Segoe UI'; color:#93efd2; letter-spacing: 1px;}
QLabel#title {font: 600 12pt 'Segoe UI';}
QLabel#muted {color: #a3bac1;}
QLabel#mono {color: #bad4da; font: 10pt 'Consolas';}
QLabel#big {font: 600 48pt 'Segoe UI';}
QLabel#numbers {font: 600 16pt 'Segoe UI'; color:#93efd2;}
QLabel#warning {background:#402e22; border-radius:8px; color:#ffcf90;padding: 8px;}
QLabel#caution {color:#ffcf90; font-weight:600;}
QPushButton, QComboBox {border: 1px solid #34505a; border-radius: 9px;
 background: #192f38; padding: 8px 13px; font-weight:600;}
QPushButton:hover, QComboBox:hover {background:#23424c;}
QPushButton:pressed {background:#31515a;}
QPushButton:disabled, QComboBox:disabled {background:#18272e;color:#80969d;border-color:#253e46;}
QPushButton#primary {color: #0a322e; background: #93efd2; border: none; padding: 10px 19px;}
QPushButton#primary:hover {background:#b7f8e1;}
QPushButton#primary:disabled {background:#558479;}
QPushButton#text {border: none; color: #a6cdd0; text-align:left; padding: 2px;
 background:transparent;}
QPushButton#text:hover {color:white;}
QComboBox QAbstractItemView {background:#172a33;selection-background-color:#32645f;}
QCheckBox {spacing: 8px;}
QCheckBox::indicator {width: 16px; height: 16px;}
QProgressBar {height: 6px; border:0; background: #273e46; border-radius:3px;}
QProgressBar::chunk {background: #93efd2; border-radius:3px;}
QToolTip {background:#142830; color:white; border:1px solid #31515a;}
"""
