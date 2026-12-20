import io
import time
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from gtts import gTTS
from ultralytics import YOLO

# 1. Cấu hình trang Web gọn gàng, chuẩn trình bày học thuật
st.set_page_config(
    page_title="Nhận diện Ngôn ngữ Ký hiệu VSL - YOLOv8",
    page_icon="🤟",
    layout="wide"
)

# Tùy chỉnh CSS nhẹ để giao diện sáng sủa, không rườm rà
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        .tieu-de-chinh {
            font-size: 1.75rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }
        .thong-tin-sv {
            color: #555555;
            font-size: 0.95rem;
            margin-bottom: 1rem;
        }
        .the-ket-qua {
            border: 1px solid #d9dee7;
            border-radius: 10px;
            padding: 16px;
            background-color: #f8fafc;
            margin-bottom: 12px;
        }
        .nhan-lon {
            font-size: 1.8rem;
            font-weight: 700;
            color: #0f4c81;
            margin: 4px 0;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# 2. Danh sách 8 lớp cố định (ID 0 -> 7) theo bộ dữ liệu VSL
TEN_HIEN_THI = {
    0: "Bạn",
    1: "Xin lỗi",
    2: "Uống",
    3: "Tên",
    4: "Việt Nam",
    5: "Cảm ơn",
    6: "Đói bụng",
    7: "Ăn"
}

# 3. Nạp mô hình YOLOv8n một lần để tránh tải lại nhiều lần
@st.cache_resource
def tai_mo_hinh():
    return YOLO("best.pt")

# 4. Tạo âm thanh tiếng Việt và lưu đệm để phát mượt hơn
@st.cache_data
def tao_am_thanh_tieng_viet(van_ban):
    tts = gTTS(text=van_ban, lang="vi")
    bo_dem = io.BytesIO()
    tts.write_to_fp(bo_dem)
    bo_dem.seek(0)
    return bo_dem.read()

# 5. Hàm suy luận trên một khung hình (trả về ảnh vẽ khung, danh sách kết quả và FPS)
def nhan_dien_khung_hinh(anh_bgr, model, nguong_conf):
    t_bat_dau = time.time()
    ket_qua = model.predict(source=anh_bgr, imgsz=640, conf=nguong_conf, verbose=False)[0]
    thoi_gian_xu_ly = max(time.time() - t_bat_dau, 1e-5)
    fps = 1.0 / thoi_gian_xu_ly

    anh_ve = ket_qua.plot()
    danh_sach_phat_hien = []

    for box in ket_qua.boxes:
        cls_id = int(box.cls[0])
        do_tin_cay = float(box.conf[0])
        ten_vi = TEN_HIEN_THI.get(cls_id, ket_qua.names[cls_id])
        danh_sach_phat_hien.append({
            "Ký hiệu": ten_vi,
            "ID": cls_id,
            "Độ tin cậy (%)": round(do_tin_cay * 100, 1)
        })

    # Sắp xếp giảm dần theo độ tin cậy
    danh_sach_phat_hien.sort(key=lambda x: x["Độ tin cậy (%)"], reverse=True)
    return anh_ve, danh_sach_phat_hien, fps

# 6. Hàm hiển thị khu vực kết quả đồng nhất cho cả 3 chế độ
def hien_thi_ket_qua(cot_trai, cot_phai, anh_ve, phat_hien, fps, bat_am_thanh, khoa_am_thanh):
    with cot_trai:
        st.image(
            cv2.cvtColor(anh_ve, cv2.COLOR_BGR2RGB),
            caption=f"Khung hình sau nhận diện | Tốc độ: {fps:.1f} FPS",
            use_container_width=True
        )

    with cot_phai:
        if phat_hien:
            top1 = phat_hien[0]
            nhan_chinh = top1["Ký hiệu"]
            conf_chinh = top1["Độ tin cậy (%)"]

            st.markdown(
                f"""
                <div class="the-ket-qua">
                    <div style="font-size: 0.85rem; color: #64748b;">KÝ HIỆU NHẬN DIỆN CHÍNH</div>
                    <div class="nhan-lon">{nhan_chinh}</div>
                    <div>Độ tin cậy: <b>{conf_chinh:.1f}%</b> &nbsp;|&nbsp; Tốc độ: <b>{fps:.1f} FPS</b></div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Lưu lịch sử nhận diện để đối chiếu khi test
            if "lich_su" not in st.session_state:
                st.session_state.lich_su = []
            if not st.session_state.lich_su or st.session_state.lich_su[-1] != nhan_chinh:
                st.session_state.lich_su.append(nhan_chinh)
                st.session_state.lich_su = st.session_state.lich_su[-8:]

            # Phát giọng nói tiếng Việt nếu được bật
            if bat_am_thanh:
                if "nhan_da_doc" not in st.session_state:
                    st.session_state.nhan_da_doc = ""
                if khoa_am_thanh != "realtime" or nhan_chinh != st.session_state.nhan_da_doc:
                    st.session_state.nhan_da_doc = nhan_chinh
                    audio_bytes = tao_am_thanh_tieng_viet(nhan_chinh)
                    st.audio(audio_bytes, format="audio/mp3", autoplay=True)

            st.markdown("**Chi tiết các khung phát hiện:**")
            st.dataframe(phat_hien, use_container_width=True, hide_index=True)
        else:
            st.markdown(
                f"""
                <div class="the-ket-qua">
                    <div style="font-size: 0.85rem; color: #64748b;">TRẠNG THÁI</div>
                    <div style="font-size: 1.15rem; font-weight: 600; margin: 6px 0;">Chưa phát hiện cử chỉ tay đạt ngưỡng</div>
                    <div style="color: #64748b;">Tốc độ xử lý: {fps:.1f} FPS</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        if st.session_state.get("lich_su"):
            st.caption("Chuỗi ký hiệu gần đây: " + " → ".join(st.session_state.lich_su))

# ================= GIAO DIỆN CHÍNH =================
st.markdown('<div class="tieu-de-chinh">Hệ thống Nhận diện Ngôn ngữ Ký hiệu Tiếng Việt (YOLOv8)</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="thong-tin-sv">Sinh viên: <b>Phạm Quang Duy</b> (DTC235200139) – Lớp CN CNTT K22A | GVHD: TS. Quách Xuân Trưởng – ICTU</div>',
    unsafe_allow_html=True
)

# 4 thẻ thông số tổng quan
m1, m2, m3, m4 = st.columns(4)
m1.metric("Mô hình", "YOLOv8n")
m2.metric("Số lớp cử chỉ", "8 lớp VSL")
m3.metric("Kích thước ảnh", "640 × 640")
fps_hien_thi = st.session_state.get("fps_gan_nhat", 0.0)
m4.metric("Tốc độ gần nhất", f"{fps_hien_thi:.1f} FPS" if fps_hien_thi > 0 else "Sẵn sàng")

st.divider()

# Thanh điều khiển bên trái
st.sidebar.header("Cấu hình nhận diện")
che_do = st.sidebar.radio(
    "Chọn chế độ kiểm thử:",
    [
        "Tải ảnh tĩnh (JPG / PNG)",
        "Chụp ảnh qua Webcam",
        "Nhận diện Webcam trực tiếp"
    ]
)
nguong_conf = st.sidebar.slider("Ngưỡng tin cậy (Confidence):", 0.20, 0.90, 0.45, 0.05)
bat_am_thanh = st.sidebar.checkbox("Phát giọng đọc tiếng Việt (gTTS)", value=True)

if st.sidebar.button("Xóa lịch sử ký hiệu"):
    st.session_state.lich_su = []
    st.session_state.nhan_da_doc = ""

with st.sidebar.expander("Danh sách 8 lớp chuẩn"):
    for idx, ten in TEN_HIEN_THI.items():
        st.write(f"- **{idx}**: {ten}")

# Nạp mô hình từ tệp best.pt cùng thư mục
try:
    model = tai_mo_hinh()
except Exception as e:
    st.error(f"Không nạp được tệp 'best.pt' trong thư mục hiện tại. Chi tiết: {e}")
    st.stop()

cot_trai, cot_phai = st.columns([1.35, 1.0], gap="large")

# --- CHẾ ĐỘ 1: TẢI ẢNH TĨNH ---
if che_do == "Tải ảnh tĩnh (JPG / PNG)":
    file_anh = st.file_uploader("Tải ảnh cử chỉ tay để kiểm tra...", type=["jpg", "jpeg", "png"])
    if file_anh is not None:
        anh_pil = Image.open(file_anh).convert("RGB")
        anh_bgr = cv2.cvtColor(np.array(anh_pil), cv2.COLOR_RGB2BGR)
        anh_ve, phat_hien, fps = nhan_dien_khung_hinh(anh_bgr, model, nguong_conf)
        st.session_state.fps_gan_nhat = fps
        hien_thi_ket_qua(cot_trai, cot_phai, anh_ve, phat_hien, fps, bat_am_thanh, "static")

# --- CHẾ ĐỘ 2: CHỤP ẢNH QUA WEBCAM ---
elif che_do == "Chụp ảnh qua Webcam":
    anh_cam = st.camera_input("Đưa bàn tay vào khung hình và bấm chụp")
    if anh_cam is not None:
        anh_pil = Image.open(anh_cam).convert("RGB")
        anh_bgr = cv2.cvtColor(np.array(anh_pil), cv2.COLOR_RGB2BGR)
        anh_ve, phat_hien, fps = nhan_dien_khung_hinh(anh_bgr, model, nguong_conf)
        st.session_state.fps_gan_nhat = fps
        hien_thi_ket_qua(cot_trai, cot_phai, anh_ve, phat_hien, fps, bat_am_thanh, "camera_shot")

# --- CHẾ ĐỘ 3: NHẬN DIỆN WEBCAM TRỰC TIẾP ---
else:
    chay_cam = st.checkbox("Bật Webcam nhận diện liên tục", value=False)
    vung_trai = cot_trai.empty()
    vung_phai = cot_phai.empty()

    if chay_cam:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Không mở được Webcam. Hãy kiểm tra quyền camera hoặc tắt ứng dụng đang chiếm camera.")
        else:
            while chay_cam:
                ret, frame = cap.read()
                if not ret:
                    st.warning("Mất tín hiệu từ Webcam.")
                    break

                frame = cv2.flip(frame, 1)
                anh_ve, phat_hien, fps = nhan_dien_khung_hinh(frame, model, nguong_conf)
                st.session_state.fps_gan_nhat = fps

                with vung_trai.container():
                    st.image(
                        cv2.cvtColor(anh_ve, cv2.COLOR_BGR2RGB),
                        caption=f"Webcam trực tiếp | Tốc độ: {fps:.1f} FPS",
                        use_container_width=True
                    )

                with vung_phai.container():
                    if phat_hien:
                        top1 = phat_hien[0]
                        nhan_chinh = top1["Ký hiệu"]
                        conf_chinh = top1["Độ tin cậy (%)"]
                        st.markdown(
                            f"""
                            <div class="the-ket-qua">
                                <div style="font-size: 0.85rem; color: #64748b;">KÝ HIỆU NHẬN DIỆN CHÍNH</div>
                                <div class="nhan-lon">{nhan_chinh}</div>
                                <div>Độ tin cậy: <b>{conf_chinh:.1f}%</b> &nbsp;|&nbsp; Tốc độ: <b>{fps:.1f} FPS</b></div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                        if bat_am_thanh:
                            if "nhan_da_doc" not in st.session_state:
                                st.session_state.nhan_da_doc = ""
                            if nhan_chinh != st.session_state.nhan_da_doc:
                                st.session_state.nhan_da_doc = nhan_chinh
                                audio_bytes = tao_am_thanh_tieng_viet(nhan_chinh)
                                st.audio(audio_bytes, format="audio/mp3", autoplay=True)
                        st.dataframe(phat_hien, use_container_width=True, hide_index=True)
                    else:
                        st.markdown(
                            f"""
                            <div class="the-ket-qua">
                                <div style="font-size: 0.85rem; color: #64748b;">TRẠNG THÁI</div>
                                <div style="font-size: 1.15rem; font-weight: 600; margin: 6px 0;">Đang quét cử chỉ tay...</div>
                                <div style="color: #64748b;">Tốc độ xử lý: {fps:.1f} FPS</div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
            cap.release()