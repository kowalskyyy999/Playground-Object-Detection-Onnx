use opencv::core::Vector;
use opencv::prelude::*;
use opencv::{highgui, imgcodecs, videoio, Result};

use core::time;
use image::imageops::FilterType;
use image::{
    DynamicImage, EncodableLayout, GenericImage, GenericImageView, ImageBuffer, ImageFormat, Pixel,
    Rgb, RgbImage, Rgba, RgbaImage,
};
use ndarray::{s, Array, Array2, ArrayBase, Axis, DataShared, Dim, IxDyn, IxDynImpl, OwnedRepr};
use ort::{session::Session, Environment, SessionBuilder, Value};
use raqote::{DrawOptions, DrawTarget, LineJoin, PathBuilder, SolidSource, Source, StrokeStyle};
// use show_image::{event, AsImageView, WindowOptions};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
struct BoundingBox {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
}

fn intersection(box1: &BoundingBox, box2: &BoundingBox) -> f32 {
    (box1.x2.min(box2.x2) - box1.x1.max(box2.x1)) * (box1.y2.min(box2.y2) - box1.y1.max(box2.y1))
}

fn union(box1: &BoundingBox, box2: &BoundingBox) -> f32 {
    ((box1.x2 - box1.x1) * (box1.y2 - box1.y1)) + ((box2.x2 - box2.x1) * (box2.y2 - box2.y1))
        - intersection(box1, box2)
}

const YOLO_CLASSES: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

fn load_model() -> Session {
    let mut env = Arc::new(
        Environment::builder()
            .with_name("Real Time Object Detection")
            .build()
            .unwrap()
            .into_arc(),
    );

    let model = SessionBuilder::new(&env)
        .unwrap()
        .with_intra_threads(4)
        .unwrap()
        .with_inter_threads(4)
        .unwrap()
        .with_optimization_level(ort::GraphOptimizationLevel::Level3)
        .unwrap()
        .with_model_from_file(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("models")
                .join("yolo11s.onnx"),
        )
        .unwrap();
    model
}

fn preprocessing_img(
    img: &DynamicImage,
) -> (
    u32,
    u32,
    ArrayBase<OwnedRepr<f32>, Dim<IxDynImpl>>,
    time::Duration,
) {
    // let start = Instant::now();
    let start = Instant::now();
    let (img_width, img_height) = (img.width(), img.height());

    let img = img.resize_exact(640, 640, image::imageops::FilterType::Nearest);
    let rgb = img.to_rgb8();

    let flat_data: Vec<f32> = rgb.to_vec().into_iter().map(|v| v as f32 / 255.).collect();
    // let shape: Vec<f32> = [1., 3., 640., 640.].to_vec();
    let img_array = ndarray::Array::from_shape_vec((640, 640, 3), flat_data)
        .unwrap()
        .permuted_axes([2, 0, 1]) // to CHW
        .insert_axis(ndarray::Axis(0))
        .into_dyn();
    println!("Elapsed Preprocessing Image: {:?}", start.elapsed());
    let elapsed = start.elapsed();

    (img_width, img_height, img_array, elapsed)
}

// fn preprocessing_img(img: &DynamicImage) -> (u32, u32, ArrayBase<OwnedRepr<f32>, Dim<IxDynImpl>>) {
//     let (img_width, img_height) = (img.width(), img.height());
//     let img_resize = img.resize_exact(640, 640, FilterType::Nearest);
//     let mut input = Array::zeros((1, 3, 640, 640)).into_dyn();
//     for pixel in img_resize.pixels() {
//         let x = pixel.0 as usize;
//         let y = pixel.1 as usize;
//         let [r, g, b, _] = pixel.2 .0;
//         input[[0, 0, y, x]] = (r as f32) / 255.0;
//         input[[0, 1, y, x]] = (g as f32) / 255.0;
//         input[[0, 2, y, x]] = (b as f32) / 255.0;
//     }
//     println!("{:?}", input);
//     (img_width, img_height, input)
// }

fn postprocessing_img(
    outputs: Vec<Value<'static>>,
    dimensions: (u32, u32),
) -> (RgbaImage, time::Duration) {
    let start = Instant::now();
    let img_width = dimensions.0;
    let img_height = dimensions.1;
    let output = outputs
        .get(0)
        .unwrap()
        .try_extract::<f32>()
        .unwrap()
        .view()
        .t()
        .into_owned();
    let mut boxes = Vec::new();
    let output = output.slice(s![.., .., 0]);
    for row in output.axis_iter(Axis(0)) {
        let row: Vec<_> = row.iter().copied().collect();
        let (class_id, prob) = row
            .iter()
            .skip(4)
            .enumerate()
            .map(|(index, value)| (index, *value))
            .reduce(|accum, row| if row.1 > accum.1 { row } else { accum })
            .unwrap();
        if prob < 0.5 {
            continue;
        }
        let label = YOLO_CLASSES[class_id];
        let xc = row[0] / 640. * (img_width as f32);
        let yc = row[1] / 640. * (img_height as f32);
        let w = row[2] / 640. * (img_width as f32);
        let h = row[3] / 640. * (img_height as f32);
        boxes.push((
            BoundingBox {
                x1: xc - w / 2.,
                y1: yc - h / 2.,
                x2: xc + w / 2.,
                y2: yc + h / 2.,
            },
            label,
            prob,
        ));
    }
    boxes.sort_by(|box1, box2| box2.2.total_cmp(&box1.2));
    let mut result = Vec::new();

    while !boxes.is_empty() {
        result.push(boxes[0]);
        boxes = boxes
            .iter()
            .filter(|box1| intersection(&boxes[0].0, &box1.0) / union(&boxes[0].0, &box1.0) < 0.7)
            .copied()
            .collect();
    }

    let mut dt = DrawTarget::new(img_width as _, img_height as _);
    for (bbox, label, _confidence) in result {
        let mut pb = PathBuilder::new();
        pb.rect(bbox.x1, bbox.y1, bbox.x2 - bbox.x1, bbox.y2 - bbox.y1);
        let path = pb.finish();
        let color = match label {
            "baseball bat" => SolidSource {
                r: 0x00,
                g: 0x10,
                b: 0x80,
                a: 0x80,
            },
            "baseball glove" => SolidSource {
                r: 0x20,
                g: 0x80,
                b: 0x40,
                a: 0x80,
            },
            _ => SolidSource {
                r: 0x80,
                g: 0x10,
                b: 0x40,
                a: 0x80,
            },
        };

        dt.stroke(
            &path,
            &Source::Solid(color),
            &StrokeStyle {
                join: LineJoin::Round,
                width: 4.,
                ..StrokeStyle::default()
            },
            &DrawOptions::new(),
        );
    }

    let buf = dt.get_data();
    // let mut img = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(img_width as u32, img_height as u32);
    let mut overlay: RgbaImage = ImageBuffer::new(img_width, img_height);
    for (x, y, pixel) in overlay.enumerate_pixels_mut() {
        let p = buf[(y as usize) * img_width as usize + (x as usize)];
        let a = (p >> 24) as u8;
        let r = (p >> 16) as u8;
        let g = (p >> 8) as u8;
        let b = p as u8;

        // Un-premultiply alpha (raqote stores premultiplied ARGB)
        let r = if a > 0 {
            (r as u16 * 255 / a as u16) as u8
        } else {
            0
        };
        let g = if a > 0 {
            (g as u16 * 255 / a as u16) as u8
        } else {
            0
        };
        let b = if a > 0 {
            (b as u16 * 255 / a as u16) as u8
        } else {
            0
        };

        *pixel = Rgba([r, g, b, a]);
    }
    println!("Elapsed Postprocessing Image: {:?}", start.elapsed());
    (overlay, start.elapsed())
}
fn inference(
    sess: &Session,
    img_input: ArrayBase<OwnedRepr<f32>, Dim<IxDynImpl>>,
) -> (Vec<Value<'static>>, time::Duration) {
    let start = Instant::now();
    let input = &img_input.as_standard_layout();
    let model_input = vec![Value::from_array(sess.allocator(), input).unwrap()];
    let outputs = sess.run(model_input).unwrap();
    println!("Elapsed inference: {:?}", start.elapsed());
    (outputs, start.elapsed())
}

fn main() -> Result<()> {
    let window = "video capture";
    highgui::named_window(window, highgui::WINDOW_AUTOSIZE)?;
    // let mut cam = videoio::VideoCapture::new(0, videoio::CAP_ANY)?; // 0 is the default camera
    let mut cam = videoio::VideoCapture::from_file("data/sample.mp4", videoio::CAP_ANY)?;
    // let opened = videoio::VideoCapture::is_opened(&cam)?;
    // println!("{:?}", cam.is_opened());
    if !cam.is_opened()? {
        panic!("Unable to open default camera!");
    }

    let session_inference = load_model();
    let mut iteration = 1;

    let mut preprocess = Vec::new();
    let mut infer = Vec::new();
    let mut postprocess = Vec::new();

    loop {
        let start = Instant::now();
        let mut frame = Mat::default();
        cam.read(&mut frame)?;
        // if frame.size()?.width > 0 {
        //     highgui::imshow(window, &frame)?;
        // }

        let mut encoded_image_buffer = Vector::new();
        let params = Vector::new();

        let _ = imgcodecs::imencode(".jpg", &frame, &mut encoded_image_buffer, &params).unwrap();

        let img = image::io::Reader::new(std::io::Cursor::new(encoded_image_buffer.as_slice()))
            .with_guessed_format()
            .unwrap()
            .decode()
            .unwrap();
        let img_preprocess = preprocessing_img(&img);

        let outputs = inference(&session_inference, img_preprocess.2);
        let dimensions = (img_preprocess.0, img_preprocess.1);
        let (overlay, elaps) = postprocessing_img(outputs.0, dimensions);
        // let mut img_detect = img.to_rgba8();
        // image::imageops::overlay(&mut img_detect, &overlay, 0, 0);
        // img_detect.save(format!("output_{iteration}.png")).unwrap();
        iteration += 1;
        let duration = start.elapsed();
        preprocess.push(img_preprocess.3);
        infer.push(outputs.1);
        postprocess.push(elaps);

        println!("Elapsed Total: {:?}\n", duration);
    }
}
