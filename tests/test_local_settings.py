"""Exercise configuration at process startup, before modules cache the settings."""
import os
import subprocess
import sys


def test_custom_fit_and_paths(tmp_path):
    env = dict(os.environ, LEMON_WAIST_MIN='28', LEMON_WAIST_MAX='30',
               LEMON_MIN_INSEAM='29', LEMON_INSEAM_TARGET='30',
               LEMON_EXCLUDED_SIZES='L, XL', LEMON_IMAGE_DIR=str(tmp_path))
    subprocess.run([sys.executable, '-c', '''
from lemon_app.big_brother import fit_advice
from lemon_app.filters import deterministic_reject_reason
from lemon_app import config
import os

for size, category, blocked in [('29x30', 'pants', False), ('34x34', 'pants', True),
                                ('Medium', 'tops', False), ('XL', 'tops', True)]:
    item = dict(price=12, size=size, category=category, title='Mens ' + size)
    assert bool(deterministic_reject_reason(item)) == blocked, size
    assert fit_advice(item).misfit == blocked, size
assert str(config.IMAGE_DIR) == os.environ['LEMON_IMAGE_DIR']
'''], env=env, check=True)
