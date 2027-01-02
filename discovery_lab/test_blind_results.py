import json
import subprocess
import sys


def test_results_cli_resamples_pairs_and_handles_ties(tmp_path):
    fixture = tmp_path / 'paired.csv'
    fixture.write_text('like,full,moda,siglip,outerwear,diverse\n' +
                       ''.join(f'{int(i<25)},{i+1},{i+1},25.5,0,{50-i}\n' for i in range(50)))
    cmd = [sys.executable, '-m', 'discovery_lab.blind_results', '--input', str(fixture)]
    result = json.loads(subprocess.check_output(cmd))
    assert result['full']['auc'] == [1.0, 1.0, 1.0]
    assert result['siglip']['auc'] == [0.5, 0.5, 0.5]
    assert result['full_minus_moda'] == [0.0, 0.0, 0.0]
    assert result['full_minus_siglip'] == [0.5, 0.5, 0.5]
    assert result['diverse']['likes20'] == 0
    assert result['full']['likes20'] == 20
