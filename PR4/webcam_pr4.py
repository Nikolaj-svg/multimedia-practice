import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description='Демонстрация детектора строительных касок')
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--conf', type=float, default=0.302)
    parser.add_argument('--image', type=Path, help='Проверить то же предсказание на одном изображении')
    parser.add_argument('--output', type=Path, default=Path('helmet_prediction.jpg'))
    args = parser.parse_args()
    model = YOLO(args.weights, task='detect')

    def annotate(image):
        return model.predict(image, imgsz=416, conf=args.conf, device='cpu', verbose=False)[0].plot()

    if args.image:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise OSError(f'Не удалось открыть {args.image}')
        if not cv2.imwrite(str(args.output), annotate(frame)):
            raise OSError(f'Не удалось сохранить {args.output}')
        print(args.output)
        return

    camera = cv2.VideoCapture(args.camera)
    try:
        if not camera.isOpened():
            raise OSError('Камера недоступна. Проверь разрешение ОС и номер --camera.')
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            cv2.imshow('PR4 | Helmet detector | Q to quit', annotate(frame))
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
