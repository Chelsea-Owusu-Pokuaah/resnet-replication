import os
import zipfile

# prepare the dataset
# unzip the dataset
if not os.path.exists('./data/cifar-10-batches-py'):
    with zipfile.ZipFile('./data/cifar-10-python.tar.gz', 'r') as zip_ref:
        zip_ref.extractall('./data')
else:
    print("dataset already unzipped")

print("dataset unzipped successfully")

