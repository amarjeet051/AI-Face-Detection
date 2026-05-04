import os
import urllib.request
import urllib.parse
import json
import ssl

ssl._create_default_https_context = ssl._create_unverified_context

celebrities = [
    "Elon Musk",
    "Taylor Swift",
    "Barack Obama",
    "Leonardo DiCaprio",
    "Robert Downey Jr.",
    "Scarlett Johansson",
    "Tom Cruise",
    "Angelina Jolie",
    "Brad Pitt",
    "Lionel Messi",
    "Will Smith",
    "Johnny Depp",
    "Rihanna",
    "Keanu Reeves",
    "Zendaya"
]

dataset_dir = r"c:\Users\hp\Desktop\AI Face Detection\dataset"

print("Starting to download celebrity photos from Wikipedia...")
for celeb in celebrities:
    title = urllib.parse.quote(celeb.replace(" ", "_"))
    url = f"https://en.wikipedia.org/w/api.php?action=query&titles={title}&prop=pageimages&format=json&pithumbsize=800"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'FaceRecognitionBot/1.0'})
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode())
            pages = data["query"]["pages"]
            page = list(pages.values())[0]
            if "thumbnail" in page:
                img_url = page["thumbnail"]["source"]
                celeb_dir = os.path.join(dataset_dir, celeb)
                os.makedirs(celeb_dir, exist_ok=True)
                img_path = os.path.join(celeb_dir, "photo1.jpg")
                
                print(f"Downloading {celeb}... ({img_url})")
                req_img = urllib.request.Request(img_url, headers={'User-Agent': 'FaceRecognitionBot/1.0'})
                with urllib.request.urlopen(req_img) as resp_img:
                    with open(img_path, 'wb') as f:
                        f.write(resp_img.read())
            else:
                print(f"No image found for {celeb}")
    except Exception as e:
        print(f"Error downloading {celeb}: {e}")

print("Done! Restart your Face Recognition GUI to load the new dataset.")
