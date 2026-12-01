#ifndef IMAGE_H
#define IMAGE_H

typedef struct {
	int width;
	int height;
	unsigned char* data;
} Image;

int image_load_bmp(const char* filename, Image* image);
int image_save_bmp(const char* filename, const Image* image);
void image_free(Image* image);

#endif