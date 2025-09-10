import os
import shutil

from preprocessing import *
import multiprocessing
import tensorflow as tf


def get_record_raw(dataset):
    file = []
    for root, _, files in os.walk(dataset):
        for f in files:
            if '.hea' in f:
                file.append(os.path.join(root, f))
    return file


def get_record_preprocessed(mode):
    if not os.path.exists(PREPROCESSED_DATA_DIR + mode):
        os.makedirs(PREPROCESSED_DATA_DIR + 'train')
        os.makedirs(PREPROCESSED_DATA_DIR + 'eval')

        for file in os.listdir(PREPROCESSED_DATA_DIR):
            if file.endswith('.tfrecord') is False:
                continue

            if (os.path.basename(file)).split('.')[0] in DS1:
                shutil.move(PREPROCESSED_DATA_DIR + file, PREPROCESSED_DATA_DIR + 'train/' + os.path.basename(file))
            else:
                shutil.move(PREPROCESSED_DATA_DIR + file, PREPROCESSED_DATA_DIR + 'eval/' + os.path.basename(file))


    return sorted(os.listdir(PREPROCESSED_DATA_DIR + mode))


def _bytes_feature(value):
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def _float_feature(value):
    return tf.train.Feature(float_list=tf.train.FloatList(value=value))


def _int64_feature(value):
    return tf.train.Feature(int64_list=tf.train.Int64List(value=value))


def save_tf_record(file_path, separate=None):
    file_name = file_path.split('/')[-1][:-4] if separate is None \
        else file_path.split('/')[-1][:-4] + '.' + str(int(separate))
    # print('Generating {}.tfrecord'.format(file_name))
    if os.path.exists(PREPROCESSED_DATA_DIR + file_name + '.tfrecord'):
        print('File ' + file_name + '.tfrecord is already.')
        return

    data, label = preprocess_data(file_path, separate)
    label = tf.keras.utils.to_categorical(label, 2).astype('int8')
    print('filename:', file_name, 'data_shape=', data.shape, 'label_shape=', label.shape)

    with tf.io.TFRecordWriter(PREPROCESSED_DATA_DIR + file_name + '.tfrecord') as writer:
        for index in range(data.shape[0]):
            feature = {'image': _float_feature(data[index].flatten().tolist()),
                       'label': _int64_feature(label[index].flatten().tolist())}

            example = tf.train.Example(features=tf.train.Features(feature=feature))
            writer.write(example.SerializeToString())


def generate_data(data_set, separate=None, max_workers=4):
    """
    Generate data with a limited number of concurrent processes

    Args:
        data_set: List of file paths to process
        separate: Parameter to pass to save_tf_record
        max_workers: Maximum number of concurrent processes to use
    """
    print('Generating data...')
    if not os.path.exists(PREPROCESSED_DATA_DIR):
        os.makedirs(PREPROCESSED_DATA_DIR)

    # Process files in batches
    for i in range(0, len(data_set), max_workers):
        batch = data_set[i:i + max_workers]
        processes = []

        # Start processes for the current batch
        for file_path in batch:
            p = multiprocessing.Process(target=save_tf_record, args=(file_path, separate))
            processes.append(p)
            p.start()

        # Wait for all processes in the batch to finish
        for process in processes:
            process.join()

    print('Finish generating data...')

    # Process the second part if separate is provided
    if separate:
        print('Generating data part 2...')

        # Process files in batches for part 2
        for i in range(0, len(data_set), max_workers):
            batch = data_set[i:i + max_workers]
            processes = []

            # Start processes for the current batch
            for file_path in batch:
                p = multiprocessing.Process(target=save_tf_record, args=(file_path, separate + 1))
                processes.append(p)
                p.start()

            # Wait for all processes in the batch to finish
            for process in processes:
                process.join()

        print('Finish generating data part 2...')


def parse_batch(record_batch):
    # Create a description of the features
    feature_description = {
        'image': tf.io.FixedLenFeature([NEIGHBOUR_POINT, 1], tf.float32),
        'label': tf.io.FixedLenFeature([2], tf.int64),
    }
    example = tf.io.parse_example(record_batch, feature_description)
    example['label'] = tf.cast(example['label'], tf.int8)

    return example['image'], example['label']


def get_tf_records(data_set, batch_size, shuffle_buffer, prefetch_buffer, mode='train'):
    """mode = ['train', 'valid', 'test]"""
    # files = tf.data.Dataset.list_files(files)
    # ds = files.interleave(lambda x: tf.data.TFRecordDataset(x).prefetch(100)
    #                       , num_parallel_calls=os.cpu_count())
    # ds = tf.data.TFRecordDataset(PREPROCESSED_TEST_DATA_RECORD_DIR + filename + '.tfrecord',
    #                              num_parallel_reads=os.cpu_count())
    if type(data_set) != list:
        data_set = [data_set]
    files = [PREPROCESSED_DATA_DIR + mode + "/{}".format(i) for i in data_set]

    ds = tf.data.TFRecordDataset(files, num_parallel_reads=os.cpu_count())
    ds = ds.map(parse_batch, num_parallel_calls=os.cpu_count())
    if mode == 'train':
        ds = ds.shuffle(shuffle_buffer, reshuffle_each_iteration=True)
        ds = ds.repeat()
    ds = ds.batch(batch_size)
    ds = ds.prefetch(prefetch_buffer)

    return ds
