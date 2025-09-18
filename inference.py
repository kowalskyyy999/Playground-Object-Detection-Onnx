
import cv2
import numpy as np
import onnxruntime as ort
import time

# Define the YOLO classes based on your original Rust code.
YOLO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

# A simple BoundingBox class to replicate the Rust struct.
class BoundingBox:
    def __init__(self, x1, y1, x2, y2):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2

# Calculates the intersection area of two bounding boxes.
def intersection(box1, box2):
    return (min(box1.x2, box2.x2) - max(box1.x1, box2.x1)) * (min(box1.y2, box2.y2) - max(box1.y1, box2.y1))

# Calculates the union area of two bounding boxes.
def union(box1, box2):
    return ((box1.x2 - box1.x1) * (box1.y2 - box1.y1)) + ((box2.x2 - box2.x1) * (box2.y2 - box2.y1)) - intersection(box1, box2)

# Loads the ONNX model using onnxruntime.
def load_model(model_path):
    # Using the CPU provider for simplicity. You can add more providers if needed.
    return ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])

# Preprocesses the image for model inference.
def preprocessing_img(img):
    start = time.time()
    img_height, img_width, _ = img.shape

    # Resize the image to 640x640, as required by the model.
    img_resized = cv2.resize(img, (640, 640), interpolation=cv2.INTER_NEAREST)

    # Normalize pixel values to [0, 1].
    img_normalized = img_resized.astype(np.float32) / 255.0

    # Change image shape from HWC to CHW.
    img_chw = np.transpose(img_normalized, (2, 0, 1))

    # Add a batch dimension to the image.
    img_batch = np.expand_dims(img_chw, axis=0)
    
    elapsed = time.time() - start
    print(f"Elapsed Preprocessing Image: {elapsed:.4f}s")
    
    return img_width, img_height, img_batch, elapsed * 100


# Post-processes the model output to draw bounding boxes.
def postprocessing_img(outputs, dimensions):
    start = time.time()
    img_width, img_height = dimensions
    
    # Squeeze the output tensor to remove the batch dimension.
    output_tensor = np.squeeze(outputs[0])
    # Extract the output tensor and transpose it.
    output_transposed = np.transpose(output_tensor, (1, 0))

    boxes = []
    # Iterate through the predictions.
    for row in output_transposed:
        # Find the class with the highest probability and its score.
        class_id = np.argmax(row[4:])
        prob = row[4:][class_id]

        if prob < 0.5:
            continue

        label = YOLO_CLASSES[class_id]
        
        # Scale the bounding box coordinates to the original image dimensions.
        xc, yc, w, h = row[0], row[1], row[2], row[3]
        x1 = (xc - w / 2) / 640.0 * img_width
        y1 = (yc - h / 2) / 640.0 * img_height
        x2 = (xc + w / 2) / 640.0 * img_width
        y2 = (yc + h / 2) / 640.0 * img_height

        boxes.append((
            BoundingBox(x1, y1, x2, y2),
            label,
            prob
        ))

    # Sort boxes by confidence score in descending order.
    boxes.sort(key=lambda x: x[2], reverse=True)
    
    # Perform Non-Maximum Suppression (NMS).
    result = []
    while boxes:
        current_box, _, _ = boxes[0]
        result.append(boxes[0])
        
        # Remove overlapping boxes based on IoU threshold of 0.7.
        boxes = [box for box in boxes[1:] if intersection(current_box, box[0]) / union(current_box, box[0]) < 0.7]

    # Create a copy of the original image to draw on.
    result_img = np.zeros((img_height, img_width, 3), dtype=np.uint8)

    # Draw the filtered bounding boxes and labels on the image.
    for bbox, label, confidence in result:
        x1, y1, x2, y2 = int(bbox.x1), int(bbox.y1), int(bbox.y2), int(bbox.y2)
        cv2.rectangle(result_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(result_img, f"{label}: {confidence:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    elapsed = time.time() - start
    print(f"Elapsed Postprocessing Image: {elapsed:.4f}s")
    
    return result_img, elapsed * 100

# Runs the model inference.
def inference(sess, img_input):
    start = time.time()
    outputs = sess.run(None, {'images': img_input})
    elapsed = time.time() - start
    print(f"Elapsed Inference: {elapsed*1000:.4f}ms")
    return outputs, elapsed * 100

def main():
    # Load the ONNX model.
    session_inference = load_model('models/yolo11s.onnx')

    # Open the video file.
    cap = cv2.VideoCapture('data/sample.mp4')
    if not cap.isOpened():
        print("Error: Could not open video file.")
        return

    preprocess = []
    infer = []
    postprocess = []

    while True:
        start_total = time.time()
        
        ret, frame = cap.read()
        if not ret:
            print("End of video stream.")
            break
        
        # Get dimensions and preprocess the frame.
        img_width, img_height, img_preprocessed, preprocess_elapse = preprocessing_img(frame)
        
        # Run inference.
        outputs, inference_elapse = inference(session_inference, img_preprocessed)
        
        # Post-process the output and get the image with detections drawn on it.
        result_img, postprocess_elapse = postprocessing_img(outputs, (img_width, img_height))

        # Overlay the detections on the original frame.
        alpha = 0.5  # Transparency factor.
        final_frame = cv2.addWeighted(frame, 1, result_img, alpha, 0)
        
        preprocess.append(preprocess_elapse)
        infer.append(inference_elapse)
        postprocess.append(postprocess_elapse)

        # Display the resulting frame.
        cv2.imshow('Object Detection', final_frame)

        # Calculate and print the total elapsed time.
        duration = time.time() - start_total
        print(f"Elapsed Total: {duration:.1f}ms\n")
        
        # Press 'q' to exit the video stream.
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"Average Elapse time for preprocessing Image: {np.mean(preprocess):.4f}ms" )
    print(f"Average Elapse time for inference Image: {np.mean(infer):.3f}ms" )
    print(f"Average Elapse time for postprocessing Image: {np.mean(postprocess):.4f}ms")

if __name__ == "__main__":
    main()
