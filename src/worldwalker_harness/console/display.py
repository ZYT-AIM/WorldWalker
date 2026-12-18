import json
import weakref

class DisplayMethods:

    def _debug_image(self, image):
        oid = id(image)
        with self.LOCK:
            cached = self.DEBUG_IMAGE_OBJECTS.get(oid)
            if cached and cached[0]() is image and (cached[1] in self.DEBUG_IMAGES):
                key = cached[1]
                data = self.DEBUG_IMAGES[key]
                return {'type': 'image', 'url': f'/debug-image/{key}.jpg', 'width': data[1], 'height': data[2]}
        try:
            rgb = image.convert('RGB')
            width, height = rgb.size
            data = self.jpg_bytes(rgb, q=90)
        except Exception as exc:
            return {'type': 'text', 'text': f'[Could not encode the debug preview image: {exc}]'}
        with self.LOCK:
            key = self.DEBUG_IMAGE_NEXT
            self.DEBUG_IMAGE_NEXT += 1
            self.DEBUG_IMAGES[key] = (data, width, height)
            self.DEBUG_IMAGE_ORDER.append(key)
            try:
                self.DEBUG_IMAGE_OBJECTS[oid] = (weakref.ref(image), key)
            except TypeError:
                pass
            while len(self.DEBUG_IMAGE_ORDER) > self.DEBUG_IMAGE_LIMIT:
                old = self.DEBUG_IMAGE_ORDER.popleft()
                self.DEBUG_IMAGES.pop(old, None)
                for obj_id, cached in list(self.DEBUG_IMAGE_OBJECTS.items()):
                    if cached[1] == old:
                        self.DEBUG_IMAGE_OBJECTS.pop(obj_id, None)
            return {'type': 'image', 'url': f'/debug-image/{key}.jpg', 'width': width, 'height': height}

    def capture_model_request(self, messages, turn, driver, display_from=0, hidden_roles=()):
        snapshot, image_count = ([], 0)
        visible = [(index, message) for index, message in enumerate(messages) if index >= display_from and message.get('role') not in hidden_roles]
        for index, message in visible:
            parts = []
            content = message.get('content', '')
            if not isinstance(content, list):
                content = [{'type': 'text', 'text': str(content)}]
            for part in content:
                if isinstance(part, dict) and part.get('type') == 'image' and (part.get('image') is not None):
                    rendered = self._debug_image(part['image'])
                    image_count += rendered.get('type') == 'image'
                    parts.append(rendered)
                elif isinstance(part, dict) and part.get('type') == 'text':
                    parts.append({'type': 'text', 'text': str(part.get('text') or '')})
                else:
                    try:
                        text = json.dumps(part, ensure_ascii=False, default=str)
                    except Exception:
                        text = str(part)
                    parts.append({'type': 'text', 'text': text})
            snapshot.append({'index': index + 1, 'role': str(message.get('role') or 'unknown'), 'parts': parts})
        with self.LOCK:
            request_id = self.DEBUG_REQUEST_NEXT
            self.DEBUG_REQUEST_NEXT += 1
            self.DEBUG_REQUESTS[request_id] = {'id': request_id, 'turn': turn, 'driver': driver, 'message_count': len(snapshot), 'image_count': image_count, 'total_message_count': len(messages), 'messages': snapshot}
            self.DEBUG_REQUEST_ORDER.append(request_id)
            while len(self.DEBUG_REQUEST_ORDER) > self.DEBUG_REQUEST_LIMIT:
                self.DEBUG_REQUESTS.pop(self.DEBUG_REQUEST_ORDER.popleft(), None)
        self.push_event('request', request_id=request_id, turn=turn, driver=driver, message_count=len(snapshot), total_message_count=len(messages), image_count=image_count)
        return request_id

    def debug_request(self, request_id):
        with self.LOCK:
            return self.DEBUG_REQUESTS.get(request_id)

    def debug_image(self, image_id):
        with self.LOCK:
            item = self.DEBUG_IMAGES.get(image_id)
            return item[0] if item else None
