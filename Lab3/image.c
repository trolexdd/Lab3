#include "image.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#pragma pack(push, 1) //не добавлять padding между полями этих структур

typedef struct {
	uint16_t type;
	uint32_t size;
	uint16_t reserved1;
	uint16_t reserved2;
	uint32_t offset;
} BmpFileHeader;

typedef struct {
	uint32_t size;
    int32_t width;
    int32_t height;
    uint16_t planes;
    uint16_t bits_per_pixel;
    uint32_t compression;
    uint32_t image_size;
    int32_t x_pixels_per_meter;
    int32_t y_pixels_per_meter;
    uint32_t colors_used;
    uint32_t colors_important;
} BmpInfoHeader;

#pragma pack(pop) //вернуть настройки 

int image_load_bmp(const char* filename, Image* image) {
    FILE* file = fopen(filename, "rb");

    if (file == NULL) {
        printf("Cannot open file: %s\n", filename);
        return 0;
    }

    BmpFileHeader file_header;
    BmpInfoHeader info_header;

    if (fread(&file_header, sizeof(file_header), 1, file) != 1 || fread(&info_header, sizeof(info_header), 1, file) != 1) {
        printf("Cannot read BMP header\n");
        fclose(file);
        return 0;
    }

    if (file_header.type != 0x4D42)
    {
        printf("File is not BMP\n");
        fclose(file);
        return 0;
    }

    if (info_header.bits_per_pixel != 24) {
        printf("Only 24-bit BMP is supported\n");
        fclose(file);
        return 0;
    }

    if (info_header.compression != 0) {
        printf("Compressed BMP is not supported\n");
        fclose(file);
        return 0;
    }

    image->width = info_header.width;
    image->height = info_header.height;

    size_t data_size = (size_t)image->width * image->height * 3;

    image->data = malloc(data_size);

    if (image->data == NULL) {
        printf("Cannot allocate memory\n");
        fclose(file);
        return 0;
    }

    int row_size = image->width * 3;
    int padding = (4 - (row_size % 4)) % 4;

    fseek(file, file_header.offset, SEEK_SET);

    for (int y = 0; y < image->height; y++) {
        int target_y = image->height - 1 - y;

        unsigned char* row = image->data + (size_t)target_y * row_size;

        if (fread(row, 1, row_size, file) != (size_t)row_size) {
            printf("Cannot read BMP pixels\n"); 

            free(image->data);
            image->data = NULL;

            fclose(file);
            return 0;
        }

        fseek(file, padding, SEEK_CUR);

    }

    fclose(file);

    return 1;
}

void image_free(Image* image) {
    free(image->data); 

    image->data = NULL;
    image->width = 0;
    image->height = 0;
}

int image_save_bmp(const char* filename, const Image* image) {
    FILE* file = fopen(filename, "wb"); 

    if (file == NULL) {
        printf("Cannot create file: %s\n", filename);
        return 0;
    }

    int row_size = image->width * 3;
    int padding = (4 - (row_size % 4)) % 4;
    int row_size_with_padding = row_size + padding;

    BmpFileHeader file_header = { 0 };
    BmpInfoHeader info_header = { 0 };

    file_header.type = 0x4D42;
    file_header.offset = sizeof(BmpFileHeader) + sizeof(BmpInfoHeader);
    file_header.size = file_header.offset + row_size_with_padding * image->height;

    info_header.size = sizeof(BmpInfoHeader); 
    info_header.width = image->width;
    info_header.height = image->height;
    info_header.planes = 1;
    info_header.bits_per_pixel = 24;
    info_header.compression = 0;
    info_header.image_size = row_size_with_padding * image->height;

    fwrite(&file_header, sizeof(file_header), 1, file);
    fwrite(&info_header, sizeof(info_header), 1, file);

    unsigned char padding_bytes[3] = { 0,0,0 };

    for (int y = image->height - 1; y >= 0; y--) {
        const unsigned char* row = image->data + (size_t)y * row_size;

        fwrite(row, 1, row_size, file);
        
        if (padding > 0)
        {
            fwrite(padding_bytes, 1, padding, file);
        }
    }

    
    fclose(file);

    return 1;
}