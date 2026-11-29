"""No-reset serial startup. No automatic continuation of a disconnected recording."""
import re

RX1_MAC = 'e0:8c:fe:e6:79:d0'
MAC = re.compile(r'^[0-9a-f]{2}(?::[0-9a-f]{2}){5}$')
STA = re.compile(r'wifi:mode\s*:\s*sta\s*\(([0-9a-fA-F:]{17})\)')


def receiver_mac(line, expected=None):
    """RX identity from its own boot banner, never CSI rows' transmitter MAC."""
    match = STA.search(line)
    observed = match.group(1).lower() if match else None
    if observed is not None and expected is not None and observed != expected.lower():
        raise OSError('Receiver MAC mismatch; refusing this port')
    return observed


def open_no_reset(serial_factory, port_name, done, on_attempt, attempts=3):
    """Retry only opening before collection, never reading after a disconnect."""
    if not 1 <= attempts <= 5:
        raise ValueError('Open attempts must be in [1,5]')
    for attempt in range(1, attempts + 1):
        if done.is_set():
            raise OSError('Serial startup cancelled')
        on_attempt(attempt)
        port = None
        try:
            port = serial_factory(port=None, baudrate=115200, timeout=.25)
            # Set inactive line states before open; never pulse reset or write commands.
            port.dtr = False
            port.rts = False
            port.port = port_name
            port.open()
            return port
        except OSError:
            if port is not None:
                port.close()
            if attempt == attempts or done.wait(.25 * attempt):
                raise
    raise OSError('Serial startup cancelled')
