# Synthetic fixture

Run `benchmark/.venv/Scripts/python.exe benchmark/tests/make_mock_ubfc.py` from the repository root. It writes a deterministic lossless colour-patch video, synchronized UBFC-style reference rows and a provenance marker here. These generated inputs are ignored by Git. The mock route uses three disjoint colour strips and never runs face detection. Real dataset configurations always use the app's tracked regions.
