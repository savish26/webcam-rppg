"""Launch the offline, face-only desktop interface."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="Heart Project · local pulse preview")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        parser.error("Desktop extra missing. Install PySide6-Essentials with the desktop extra.")
    from app.ui.window import Window

    application = QApplication([sys.argv[0]])
    application.setApplicationName("Heart Project")
    application.setOrganizationName("Heart Project")
    application.setStyle("Fusion")
    window = Window(args.camera)
    window.show()
    return application.exec()


if __name__ == "__main__":
    sys.exit(main())
