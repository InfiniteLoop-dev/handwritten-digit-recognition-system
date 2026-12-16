"""Local JSON storage for recognition history."""
import json
from pathlib import Path
from datetime import datetime
from numbers import Integral, Real

HISTORY_FILE = Path(__file__).resolve().with_name('history.json')


def load_history():
    """Return saved records, newest first."""
    try:
        with Path(HISTORY_FILE).open('r', encoding='utf-8') as file:
            records = json.load(file)
    except FileNotFoundError:
        return []
    except (ValueError, UnicodeError) as error:
        raise OSError('History file is damaged.') from error
    if not isinstance(records, list):
        raise OSError('Invalid history format.')
    for record in records:
        if (not isinstance(record, dict)
                or type(record.get('digit')) is not int
                or not 0 <= record['digit'] <= 9
                or type(record.get('confidence')) not in (int, float)
                or not 0 <= record['confidence'] <= 1
                or not isinstance(record.get('timestamp'), str)):
            raise OSError('Invalid history record.')
    return records


def add_record(digit, confidence):
    """Save one prediction with the current local time."""
    if isinstance(digit, bool) or not isinstance(digit, Integral) or not 0 <= digit <= 9:
        raise ValueError('Digit must be an integer from 0 to 9.')
    if isinstance(confidence, bool) or not isinstance(confidence, Real) or not 0 <= confidence <= 1:
        raise ValueError('Confidence must be a number from 0 to 1.')
    records = load_history()
    records.insert(0, {
        'digit': int(digit),
        'confidence': float(confidence),
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    })
    path = Path(HISTORY_FILE)
    temp = path.with_name(path.name + '.tmp')
    try:
        with temp.open('w', encoding='utf-8') as file:
            json.dump(records, file, indent=4, allow_nan=False)
        # Path.replace API: https://docs.python.org/3/library/pathlib.html#pathlib.Path.replace
        temp.replace(path)
    except OSError:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def clear_history():
    """Delete saved recognition history."""
    Path(HISTORY_FILE).unlink(missing_ok=True)
