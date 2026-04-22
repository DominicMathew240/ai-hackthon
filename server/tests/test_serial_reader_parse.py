#!/usr/bin/env python3
import sys
import pathlib

# Ensure repository root is on sys.path so `server` package can be imported
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from server.hardware.serial_reader import parse_serial_text

cases = [
    ('{"mq135":100,"mq3":50,"mq2":25}', {'mq135':100.0,'mq3':50.0,'mq2':25.0}),
    ('MQ135_Air:100,MQ3_Alcohol:50,MQ2_Smoke:25', {'mq135':100.0,'mq3':50.0,'mq2':25.0}),
]

failed = False
for txt, expected in cases:
    res = parse_serial_text(txt)
    print('INPUT:', txt)
    print('PARSED:', res)
    # Basic checks for keys when expected values are present
    if expected.get('mq2') is not None:
        if not res or abs(res['mq2'] - expected['mq2']) > 1e-6:
            print('FAIL mq2', res)
            failed = True
    if expected.get('mq3') is not None:
        if not res or abs(res['mq3'] - expected['mq3']) > 1e-6:
            print('FAIL mq3', res)
            failed = True
    if expected.get('mq135') is not None:
        if not res or abs(res['mq135'] - expected['mq135']) > 1e-6:
            print('FAIL mq135', res)
            failed = True

if failed:
    print('Some tests failed')
    raise SystemExit(2)

print('All parse tests passed')
