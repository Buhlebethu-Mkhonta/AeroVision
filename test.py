from ultralytics import YOLO

model = YOLO("models/visdrone_person_vehicle_pilot.pt")  # load a pretrained model used in thesis

print('Model loaded successfully')
print('Task:', model.task)
print('Classes:', model.names)
print('Number of classes:', len(model.names))