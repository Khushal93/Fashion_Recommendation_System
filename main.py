import streamlit as st
import os
from PIL import Image
import numpy as np
import pickle
import tensorflow
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalMaxPooling2D
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from sklearn.neighbors import NearestNeighbors
from numpy.linalg import norm

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="Fashion Recommender",
    page_icon="👗",
    layout="wide"
)

# ---------------- CUSTOM CSS ---------------- #

st.markdown("""
<style>

[data-testid="stAppViewContainer"]{
    background: linear-gradient(135deg,#f5f7fa,#c3cfe2);
}

.title{
    text-align:center;
    font-size:50px;
    font-weight:700;
    color:#2c3e50;
    margin-top:10px;
}

.subtitle{
    text-align:center;
    font-size:18px;
    color:#555;
    margin-bottom:30px;
}

.recommend-title{
    text-align:center;
    font-size:30px;
    font-weight:bold;
    color:#2c3e50;
    margin-top:30px;
    margin-bottom:20px;
}

[data-testid="stImage"] img{
    border-radius:15px;
    box-shadow:0px 4px 15px rgba(0,0,0,0.2);
}

.stFileUploader{
    background:white;
    padding:15px;
    border-radius:15px;
    border:2px dashed #3498db;
}

.block-container{
    padding-top:2rem;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ---------------- #

st.markdown(
    '<div class="title"> Fashion Recommender System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Upload a fashion image and discover similar outfits instantly</div>',
    unsafe_allow_html=True
)

# ---------------- LOAD DATA ---------------- #

feature_list = np.array(
    pickle.load(open('embeddings.pkl', 'rb'))
)

filenames = pickle.load(
    open('filenames.pkl', 'rb')
)

# ---------------- LOAD MODEL ---------------- #

base_model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

model = tensorflow.keras.Sequential([
    base_model,
    GlobalMaxPooling2D()
])

# ---------------- FUNCTIONS ---------------- #

def save_uploaded_file(uploaded_file):
    try:
        if not os.path.exists("uploads"):
            os.makedirs("uploads")

        with open(
            os.path.join("uploads", uploaded_file.name),
            "wb"
        ) as f:
            f.write(uploaded_file.getbuffer())

        return True

    except:
        return False


def feature_extraction(img_path, model):

    img = image.load_img(
        img_path,
        target_size=(224, 224)
    )

    img_array = image.img_to_array(img)

    expanded_img_array = np.expand_dims(
        img_array,
        axis=0
    )

    preprocessed_img = preprocess_input(
        expanded_img_array
    )

    result = model.predict(
        preprocessed_img,
        verbose=0
    ).flatten()

    normalized_result = result / norm(result)

    return normalized_result


def recommend(features, feature_list):

    neighbors = NearestNeighbors(
        n_neighbors=6,
        algorithm='brute',
        metric='euclidean'
    )

    neighbors.fit(feature_list)

    distances, indices = neighbors.kneighbors(
        [features]
    )

    return indices

# ---------------- FILE UPLOADER ---------------- #

uploaded_file = st.file_uploader(
    "📤 Upload Fashion Image",
    type=['png', 'jpg', 'jpeg']
)

# ---------------- MAIN LOGIC ---------------- #

if uploaded_file is not None:

    if save_uploaded_file(uploaded_file):

        st.markdown("### Uploaded Image")

        center_col1, center_col2, center_col3 = st.columns([1,2,1])

        with center_col2:
            display_image = Image.open(uploaded_file)

            st.image(
                display_image,
                width=250
            )

        with st.spinner("🔍 Finding similar outfits..."):

            features = feature_extraction(
                os.path.join(
                    "uploads",
                    uploaded_file.name
                ),
                model
            )

            indices = recommend(
                features,
                feature_list
            )

        st.markdown(
            '<div class="recommend-title">✨ Recommended Products</div>',
            unsafe_allow_html=True
        )

        cols = st.columns(5)

        for i in range(5):
            with cols[i]:
                st.image(
                    filenames[indices[0][i]],
                    use_container_width=True
                )

    else:
        st.error(
            "❌ Error while uploading image."
        )