
import time

from ultralytics import YOLO


MODEL_PATH = "models/visdrone_person_vehicle_pilot.pt" #Path to the trained YOLO model used in the thesis
IMAGE_PATH = "data/samples/test_image.jpg" #path to the input image for object detection
OUTPUT_PATH = "data/samples/detection_result.jpg"


def main():
    # Load the trained YOLO model
    model = YOLO(MODEL_PATH)

    # Measure inference time
    start_time = time.perf_counter()

    # Run object detection on the CPU
    results = model.predict(
        source=IMAGE_PATH,
        device="cpu",
        conf=0.25,
        verbose=False,
    )

    inference_time = (time.perf_counter() - start_time) * 1000

    # Process detection results
    result = results[0]

    print("\nAeroVision - Detection Results")
    print("-" * 35)

    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = model.names[class_id]

        print(
            f"Object: {class_name} | "
            f"Confidence: {confidence:.2f}"
        )

    print("-" * 35)
    print(f"Total detections: {len(result.boxes)}")
    print(f"Inference time: {inference_time:.2f} ms")

    # Save the image with bounding boxes
    result.save(filename=OUTPUT_PATH)

    print(f"Annotated image saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
