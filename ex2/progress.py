"""Terminal bars and bounded plain-text progress for IDE/piped output."""

import os
import sys

from tqdm import tqdm


def progress_mode(stream):
    mode = os.environ.get('EX2_PROGRESS_MODE', 'auto')
    if mode == 'auto':
        return 'bar' if stream.isatty() else 'log'
    if mode not in ('bar', 'log'):
        raise ValueError('EX2_PROGRESS_MODE must be auto, bar or log')
    return mode


class progress_bar(tqdm):
    def __init__(self, iterable, **kwargs):
        stream = kwargs.get('file', sys.stderr)
        self.line_mode = progress_mode(stream) == 'log'
        kwargs.setdefault('mininterval', 10.0 if self.line_mode else 1.0)
        kwargs.setdefault('miniters', 1)
        kwargs.setdefault('dynamic_ncols', not self.line_mode)
        super().__init__(iterable, **kwargs)

    def display(self, msg=None, pos=None):
        if not self.line_mode:
            return super().display(msg=msg, pos=pos)
        if msg != '':
            self.fp.write((str(self) if msg is None else msg) + '\n')
            self.fp.flush()
        return True
