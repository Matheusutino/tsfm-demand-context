"""Wait for a batch's terminal state and process exit without using CUDA."""
import json
import os
from pathlib import Path
import sys
import time

TERMINAL = {'complete','failed','interrupted','checks_complete'}


def process_alive(pid):
    if not isinstance(pid,int) or pid <= 0:
        return False
    try:
        os.kill(pid,0)
        stat = Path(f'/proc/{pid}/stat')
        if stat.exists() and stat.read_text().rsplit(')',1)[1].split()[0]=='Z':
            return False
        return True
    except ProcessLookupError:
        return False


def wait_for_batch(folder, poll_seconds=10.):
    folder = Path(folder).resolve()
    marker = folder/'batch_status.json'
    if not marker.is_file():
        raise FileNotFoundError(f'No batch status to wait for: {marker}')
    last = None
    while True:
        state = json.loads(marker.read_text())
        label = state['state'],state.get('current_step'),state.get('pid')
        if label != last:
            print(f'Waiting for {folder}: state={label[0]}, step={label[1]}, pid={label[2]}',flush=True)
            last = label
        alive = process_alive(state.get('pid'))
        if state['state'] in TERMINAL and not alive:
            print(f'Previous batch ended with state={state["state"]}; proceeding.',flush=True)
            return
        if not alive and state['state'] not in TERMINAL:
            raise RuntimeError('Previous batch process disappeared without a terminal status; inspect it before starting new GPU work')
        time.sleep(poll_seconds)


if __name__ == '__main__':
    wait_for_batch(sys.argv[1])
