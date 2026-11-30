"""Measure backend math-library service separately from a hardware arithmetic unit."""
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median


def tanh_library_profile(path):
    from ..c550_harness.operator_trace import extract_invocations
    path = Path(path)
    payload = path.read_bytes()
    data = json.loads(gzip.decompress(payload) if path.suffix == '.gz' else payload)
    marks = data['markers']
    calls = extract_invocations(data['trace_events'], [m for group in marks.values() for m in group])
    measurements = {}
    for key, case in data['cases'].items():
        us = median(sum(event['duration_us'] for event in calls[m]) for m in marks[key])
        inst = data['counts'][key]['sdk_counts']['inst_executed']
        measurements[case['bias'],case['block'],case['rounds'],case['tanh']] = us, inst
    depths = sorted({k[2] for k in measurements})
    short, long = depths[0], depths[-1]
    evaluations = data['n'] * (long-short)
    rates = []
    for bias, block in sorted({(b,w) for b,w,_,_ in measurements}):
        def difference(tanh, which):
            return measurements[bias,block,long,tanh][which] - measurements[bias,block,short,tanh][which]
        with_us, with_inst = difference(True,0), difference(True,1)
        marginal_us = with_us - difference(False,0)
        rates.append({'affine_bias':bias, 'elements_per_cta':block,
                      'marginal_evaluations_per_us':evaluations/marginal_us,
                      'wave_instructions_per_us':with_inst/with_us,
                      'marginal_wave_instructions_per_evaluation':(with_inst-difference(False,1))/evaluations})
    return {'source':str(path),'sha256':hashlib.sha256(payload).hexdigest(),'device_uuid':data['uuid'],
            'implementation':'mcTriton FP32 mc_math_func_tanhf','unit':'sfu_tanh','measurements':rates,
            'scope':'Saturated FP32 affine recurrence, 256 threads/CTA, paired short/long loops with and without tanh. '
                    'Marginal service includes the measured dependency chain; calibration is specific to the software implementation.'}


def implementation_math_service(work_by_unit, calibration):
    if not calibration:
        return None
    unit = calibration['unit']
    evaluations = work_by_unit.get(unit, 0.)
    if not evaluations:
        return None
    rates = [row['marginal_evaluations_per_us'] for row in calibration['measurements']]
    return {'implementation':calibration['implementation'], 'semantic_evaluations':evaluations,
            'saturated_marginal_service_us':[evaluations/max(rates),evaluations/min(rates)],
            'source':calibration['source'], 'sha256':calibration['sha256'], 'scope':calibration['scope']}
