import cv2
import mean_shift as mn

if __name__ == "__main__":
    try:
        image = cv2.imread("image_2.jpg")
        if image is None:
            raise ValueError("Could not read image")

        print(f"Original image shape: {image.shape}")

        segmented = mn.mean_shift_segmentation(
            image,
            h_s=5,
            h_r=5,
            epsilon=0.1,
            max_size=400
        )

        cv2.imwrite("segmented_output.jpg", segmented)
    except Exception as e:
        print(f"Error during segmentation: {str(e)}")
