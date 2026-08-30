import os

# path_lab = '../../Датасет с болтами/Болты/'
# path_img = '../dataset_bolt/labels/train/'

IMAGES_DIR = '/Users/danila/PycharmProjects/DIPLOM/pomorcom/datasets/новые соединения/Фото/'
LABELS_DIR = '/Users/danila/PycharmProjects/DIPLOM/pomorcom/datasets/новые соединения/Лейблы/task_2312879_annotations_2026_06_08_23_09_48_ultralytics yolo detection 1.0/labels/train'

path_lab = IMAGES_DIR
path_img = LABELS_DIR

label_list = []
for file_name in os.listdir(path_lab):
    label_list.append(file_name.split('.')[0])

img_list = []
for img_name in os.listdir(path_img):
    img_list.append(img_name.split('.')[0])

diff_img = set(label_list) - set(img_list)
print(diff_img)

i = 0
j = 0
for img in diff_img:
    if img:
        try:
            os.remove(path_lab + img + '.jpg')
            print(str(i) + ' Удалено фоток: ' + img + '.jpg')
            i += 1
        except:
            j += 1
            print(f'Фото не удалено! {j}')
