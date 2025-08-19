import os
from keras.models import load_model
import pylab
import matplotlib.pyplot as plt
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog as fd

dir = os.getcwd()

pylab.rcParams['figure.figsize'] = (10.0, 8.0)
export_dir = './age_input_output/output/age_model_acc_0.791.h5'
age_model = load_model(export_dir,compile=False)

# summarize model.
#age_model.summary()
export_dir = './gender_input_output/output/gender_model_new.h5'
gender_model = load_model(export_dir,compile=False)

#gender_model.summary()
export_dir = './emotion_input_output/output/emotion_model_new.h5'
emotion_model = load_model(export_dir,compile=False)

#emotion_model.summary()
age_ranges = ['1-3', '4-10', '11-17', '18-25', '26-35', '36-46', '47-65', '66-116']
gender_ranges = ['male', 'female']
emotion_ranges = ['positive', 'negative', 'neutral']
face_cascade = cv2.CascadeClassifier('./face/cv2_cascade_classifier/haarcascade_frontalface_default.xml')

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.linkimg = None
        self.temp = dir + '/tmp.png'
        self.geometry("1300x800")
        self.configure(bg="#000000")
        self.title("Age - Gender - Emotion")
        canvas = tk.Canvas(
            self,
            bg="#000000",
            height=800,
            width=1300,
            bd=0,
            highlightthickness=0,
            relief="ridge")
        canvas.place(x=0, y=0)

        background_img = tk.PhotoImage(file=f"./UI/background.png")
        background = canvas.create_image(
            672.0, 339.5,
            image=background_img)

        img0 = tk.PhotoImage(file=f"./UI/img0.png")
        self.b0 = tk.Label(
            image=img0,
            borderwidth=0,
            highlightthickness=0,
            relief="flat")

        self.b0.place(
            x=28, y=254,
            width=575,
            height=513)

        img1 = tk.PhotoImage(file=f"./UI/img1.png")
        self.b1 = tk.Label(
            image=img1,
            borderwidth=0,
            highlightthickness=0,
            relief="flat")

        self.b1.place(
            x=699, y=254,
            width=575,
            height=513)

        img2 = tk.PhotoImage(file=f"./UI/img2.png")
        self.b2 = tk.Button(
            image=img2,
            borderwidth=0,
            highlightthickness=0,
            command=self.btnImport,
            relief="flat")

        self.b2.place(
            x=54, y=135,
            width=85,
            height=70)

        img3 = tk.PhotoImage(file=f"./UI/img3.png")
        self.b3 = tk.Button(
            image=img3,
            borderwidth=0,
            highlightthickness=0,
            command=self.btnCamera,
            relief="flat")

        self.b3.place(
            x=346, y=135,
            width=85,
            height=70)

        img4 = tk.PhotoImage(file=f"./UI/img5.png")
        self.b4 = tk.Button(
            image=img4,
            borderwidth=0,
            highlightthickness=0,
            command=self.btnVideo,
            relief="flat")

        self.b4.place(
            x=492, y=135,
            width=85,
            height=70)
        img5 = tk.PhotoImage(file=f"./UI/img4.png")
        self.b5 = tk.Button(
            image=img5,
            borderwidth=0,
            highlightthickness=0,
            command=self.btnOutput,
            relief="flat")

        self.b5.place(
            x=200, y=135,
            width=85,
            height=70)

        self.resizable(False, False)
        self.mainloop()

    def btnImport(self):
        from PIL import ImageTk, Image
        fileimg = fd.askopenfilename(initialdir=dir, title="Select Image File",
                                     filetypes=(("JPG File", ".jpg"), ("PNG File", ".png"),
                                                ("All File", ".")))
        self.linkimg = fileimg
        temp = cv2.imread(self.linkimg)
        cv2.imwrite(os.path.join(dir, 'tmp.png'), temp)
        img = Image.open(fileimg)
        resized_img = img.resize((575, 513), Image.LANCZOS)
        img_path = ImageTk.PhotoImage(resized_img)
        self.b0.configure(image=img_path)
        self.b0.image = img_path
        ####Xử Lý#####
        test_image = cv2.imread(fileimg)
        gray = cv2.cvtColor(test_image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(test_image, (x, y), (x + w, y + h), (203, 12, 255), 2)
            img_gray = gray[y:y + h, x:x + w]
            emotion_img = cv2.resize(img_gray, (48, 48), interpolation=cv2.INTER_AREA)
            emotion_image_array = np.array(emotion_img)
            emotion_input = np.expand_dims(emotion_image_array, axis=0)
            output_emotion = emotion_ranges[np.argmax(emotion_model.predict(emotion_input))]

            gender_img = cv2.resize(img_gray, (100, 100), interpolation=cv2.INTER_AREA)
            gender_image_array = np.array(gender_img)
            gender_input = np.expand_dims(gender_image_array, axis=0)
            output_gender = gender_ranges[np.argmax(gender_model.predict(gender_input))]

            age_image = cv2.resize(img_gray, (200, 200), interpolation=cv2.INTER_AREA)
            age_input = age_image.reshape(-1, 200, 200, 1)
            output_age = age_ranges[np.argmax(age_model.predict(age_input))]
            output_str = "{},{},{}".format(output_gender, output_age, output_emotion)
            cv2.putText(test_image, output_str, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

        cv2.imwrite(os.path.join(dir, 'tmp.png'), test_image)
        resized_img = Image.open(os.path.join(dir, 'tmp.png')).resize((575, 513))
        resized_photo = ImageTk.PhotoImage(resized_img)
        self.b1.configure(image=resized_photo)
        self.b1.image = resized_photo

    def btnCamera(self):
        cap = cv2.VideoCapture(1)
        # Đặt kích thước khung hình
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        while True:
            # Đọc khung hình từ camera
            (ret, frame) = cap.read()
            # Chuyển đổi khung hình sang đen trắng
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame_clone = frame.copy()
            # Nhận diện khuôn mặt
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                cv2.rectangle(frame_clone, (x, y), (x + w, y + h), (203, 12, 255), 2)

                img_gray = gray[y:y + h, x:x + w]

                # emotion_img = cv2.resize(img_gray, (48, 48), interpolation=cv2.INTER_AREA)
                # emotion_image_array = np.array(emotion_img)
                # emotion_input = np.expand_dims(emotion_image_array, axis=0)
                # output_emotion = emotion_ranges[np.argmax(emotion_model.predict(emotion_input))]

                gender_img = cv2.resize(img_gray, (100, 100), interpolation=cv2.INTER_AREA)
                gender_image_array = np.array(gender_img)
                gender_input = np.expand_dims(gender_image_array, axis=0)
                output_gender = gender_ranges[np.argmax(gender_model.predict(gender_input))]

                age_image = cv2.resize(img_gray, (200, 200), interpolation=cv2.INTER_AREA)
                age_input = age_image.reshape(-1, 200, 200, 1)
                output_age = age_ranges[np.argmax(age_model.predict(age_input))]


                #output_str = "{},{},{}".format(output_gender, output_age, output_emotion)
                output_str = "{},{}".format(output_gender, output_age)
                accuracy_threshold = 0.6  # Đặt ngưỡng độ chính xác mong muốn
                # if np.max(gender_model.predict(gender_input)) > accuracy_threshold and \
                #          np.max(age_model.predict(age_input)) > accuracy_threshold and \
                #          np.max(emotion_model.predict(emotion_input)) > accuracy_threshold:
                if np.max(gender_model.predict(gender_input)) > accuracy_threshold and \
                         np.max(age_model.predict(age_input)) > accuracy_threshold:
                         cv2.putText(frame_clone, output_str, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

            cv2.imshow("Real-time Face Recognition", frame_clone)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                break


    def btnOutput(self):
        save = fd.asksaveasfilename(defaultextension='.png', initialdir=dir, title="Save File As",
                                    filetypes=(("PNG File", ".png"), ("JPG File", ".jpg"), ("All File", ".*")))
        if save:
            try:
                img = cv2.imread(self.temp)
                cv2.imwrite(save, img)
            except Exception as e:
                print("An error occurred while saving the image:", e)
        else:
            print("No file path selected.")

    def btnVideo(self):
        file_video = fd.askopenfilename(initialdir=dir, title="Select Video File",
                                        filetypes=(("MP4 File", ".mp4"), ("All File", ".*")))
        cap = cv2.VideoCapture(file_video)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Tạo đối tượng VideoWriter để ghi video kết quả
        save = fd.asksaveasfilename(defaultextension='.mp4', initialdir=dir, title="Save Video File",
                                    filetypes=(("MP4 File", ".mp4"), ("All File", ".*")))
        if not save:
            print("No file path selected.")
            return

        # Thiết lập thông số VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = cap.get(cv2.CAP_PROP_FPS)
        out = cv2.VideoWriter(save, fourcc, fps, (width, height))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame_clone = frame.copy()
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            #faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30),flags=cv2.CASCADE_SCALE_IMAGE)


            for (x, y, w, h) in faces:
                cv2.rectangle(frame_clone, (x, y), (x + w, y + h), (203, 12, 255), 2)
                img_gray = gray[y:y + h, x:x + w]

                # emotion_img = cv2.resize(img_gray, (48, 48), interpolation=cv2.INTER_AREA)
                # emotion_image_array = np.array(emotion_img)
                # emotion_input = np.expand_dims(emotion_image_array, axis=0)
                # output_emotion = emotion_ranges[np.argmax(emotion_model.predict(emotion_input))]

                gender_img = cv2.resize(img_gray, (100, 100), interpolation=cv2.INTER_AREA)
                gender_image_array = np.array(gender_img)
                gender_input = np.expand_dims(gender_image_array, axis=0)
                output_gender = gender_ranges[np.argmax(gender_model.predict(gender_input))]

                age_image = cv2.resize(img_gray, (200, 200), interpolation=cv2.INTER_AREA)
                age_input = age_image.reshape(-1, 200, 200, 1)
                output_age = age_ranges[np.argmax(age_model.predict(age_input))]

                #output_str = "{},{},{}".format(output_gender, output_age, output_emotion)
                output_str = "{},{}".format(output_gender, output_age)
                accuracy_threshold = 0.6  # Đặt ngưỡng độ chính xác mong muốn
                # if np.max(gender_model.predict(gender_input)) > accuracy_threshold and \
                #         np.max(age_model.predict(age_input)) > accuracy_threshold and \
                #         np.max(emotion_model.predict(emotion_input)) > accuracy_threshold:
                if np.max(gender_model.predict(gender_input)) > accuracy_threshold and \
                        np.max(age_model.predict(age_input)) > accuracy_threshold:

                    cv2.putText(frame_clone, output_str, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)
                resized_frame = cv2.resize(frame_clone, (width, height), interpolation=cv2.INTER_AREA)
                out.write(resized_frame)  # Ghi khung hình vào video kết quả

            cv2.imshow("Video Face Recognition", frame_clone)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                cap.release()
                out.release()
                cv2.destroyAllWindows()
                break


if __name__ == '__main__':
    app = App()
