SAMPLING_RATE = 16_000
# Global segmentation, shared by every task (task specific selection is done at export time)
MIN_SEGMENT_DURATION = 0.3 # in seconds, shortest segment kept (short utterances are needed for speech2text)
MAX_SEGMENT_DURATION = 20 # in seconds, longer segments are split on their quietest point
SPLIT_SEARCH_START = 10 # in seconds, start of the window where the split point is searched
MAX_BLANKS_DURATION = 2 # in seconds
BATCH_SIZE = 8
