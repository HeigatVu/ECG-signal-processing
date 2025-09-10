TEST_TIME = 'run-0'
# DATABASE = 'ltdb/'
DATABASE = 'mitdb/'
PROJECT_DIR = './qrs_detection_dataset/'

SAVE_MODEL_DIR = PROJECT_DIR + 'model/' + DATABASE
TEMP_DIR = PROJECT_DIR + 'temp/'
TENSOR_BOARD_DIR = PROJECT_DIR + 'log/' + DATABASE
RESULT_DIR = PROJECT_DIR + 'result/' + DATABASE


# LTDB_DIR = '/mnt/Data_1T/PhysionetData/ltdb/'
MITDB_DIR = './qrs_detection_dataset/raw_db/mitbih/'
# AHADB_DIR = '/mnt/Data_1T/PhysionetData/ahadb/'
# ESCDB_DIR = '/mnt/Data_1T/PhysionetData/escdb/'
# NSTDB_DIR = '/mnt/Data_1T/PhysionetData/nstdb/'

PREPROCESSED_DATA_DIR = './qrs_detection_dataset/' + DATABASE
CHECK_POINT_DIR = './qrs_detection_dataset/checkpoint/' + DATABASE

FREQUENCY_SAMPLING = 250
NEIGHBOUR_POINT = int(FREQUENCY_SAMPLING * 0.1) + int(FREQUENCY_SAMPLING * 0.3) + 1
POSITIVE_RANGE = int(FREQUENCY_SAMPLING * 0.04) + 1

DATA_TYPE = 'float32'

DS1 = ['101', '106', '108', '109', '112', '114', '115', '116', '118', '119', '122', '124', '201', '203', '205', '207', '208', '209', '215', '220', '223']