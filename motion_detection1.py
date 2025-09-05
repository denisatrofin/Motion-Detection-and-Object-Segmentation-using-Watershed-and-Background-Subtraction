import cv2
import numpy as np
import matplotlib.pyplot as plt


def motion_detection(video_path, metoda="", output_path="output_watershed_combined1.mp4"):
    # Deschidem fișierul video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Eroare la deschiderea video-ului.")
        return

    # Citim primul frame
    ret, frame1 = cap.read()
    if not ret:
        print("Eroare la citirea primului frame.")
        return

    # metode de background substraction
    if metoda == "MOG2":
        backSub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=13, detectShadows=True)

    elif metoda == "KNN":
        backSub = cv2.createBackgroundSubtractorKNN(history=500, dist2Threshold=400.0, detectShadows=True)


    # citim al doilea frame
    ret, frame2 = cap.read()
    if not ret:
        print("Eroare la citirea celui de-al doilea frame.")
        return

    # Pregătim scrierea în fișier video de ieșire
    height, width = frame1.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, cap.get(cv2.CAP_PROP_FPS), (width, height))
    kernel = np.ones((3, 3), np.uint8)

    while cap.isOpened():
        # Alegem metoda de extragere a foreground-ului
        if metoda == "absdiff":
            # Diferența absolută între cadre
            diff = cv2.absdiff(frame1, frame2)
            gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        else:
            mask = backSub.apply(frame2)

            # Eliminăm umbrele: păstrăm doar pixeții cu valoarea 255 (mișcare reală)
            _, mask_clean = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)

            gray = mask_clean


        # Reducerea zgomotului cu blur și binarizare
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)

        # Eliminare zgomot (morfologie Opening)
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

        # Background sigur prin dilatare
        sure_bg = cv2.dilate(opening, kernel, iterations=3)

        # Foreground sigur prin distance transform și threshold
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.1 * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)

        # Zona necunoscută = fundal - foreground
        unknown = cv2.subtract(sure_bg, sure_fg)

        # Creare markeri pentru Watershed
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1  # markerii trebuie să înceapă de la 2
        markers[unknown == 255] = 0  # marcăm zona necunoscută cu 0

        # Aplicăm Watershed
        frame_ws = frame2.copy()
        cv2.watershed(frame_ws, markers)
        frame_ws[markers == -1] = [0, 0, 255]  # trasăm contururile în roșu

        # Desenăm bounding boxes în jurul obiectelor
        contours, _ = cv2.findContours(sure_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) > 500:
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(frame_ws, (x, y), (x + w, y + h), (255, 255, 0), 2)

        out.write(frame_ws)

        plt.figure(figsize=(18, 10))

        plt.subplot(2, 4, 1)
        plt.imshow(cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB))
        plt.title("Original Frame")
        plt.axis('off')

        plt.subplot(2, 4, 2)
        plt.imshow(gray, cmap='gray')
        plt.title("Foreground Mask")
        plt.axis('off')

        plt.subplot(2, 4, 3)
        plt.imshow(thresh, cmap='gray')
        plt.title("After Threshold")
        plt.axis('off')

        plt.subplot(2, 4, 4)
        plt.imshow(opening, cmap='gray')
        plt.title("After Opening")
        plt.axis('off')

        plt.subplot(2, 4, 5)
        plt.imshow(sure_fg, cmap='gray')
        plt.title("Sure Foreground")
        plt.axis('off')

        plt.subplot(2, 4, 6)
        plt.imshow(unknown, cmap='gray')
        plt.title("Unknown Region")
        plt.axis('off')

        plt.subplot(2, 4, 7)
        plt.imshow(cv2.cvtColor(frame_ws, cv2.COLOR_BGR2RGB))
        plt.title("Watershed Result")
        plt.axis('off')

        plt.tight_layout()
        plt.show()
        plt.close()

        frame1 = frame2
        ret, frame2 = cap.read()
        if not ret or cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f" Video final salvat la: {output_path}")


input_video = r"C:\Users\Denisa\Desktop\tdav\video2.mp4"
motion_detection(input_video, metoda="KNN")
