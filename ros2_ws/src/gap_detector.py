import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2
import numpy as np

class GapDetector(Node):
    def __init__(self):
        super().__init__('gap_detector')
        
        self.pc_sub = self.create_subscription(
            PointCloud2, '/depth_camera/points', self.pc_callback, 10)
        
        self.get_logger().info('Gap Detector запущен')
    
    def pc_callback(self, msg):
        # Читаем точки
        points = np.array([
            [p[0], p[1], p[2]] 
            for p in pc2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True)
        ])
        
        if len(points) == 0:
            return
            
        # Анализируем препятствия впереди (x > 0, близко)
        front = points[(points[:, 0] > 0.3) & (points[:, 0] < 2.0)]
        
        if len(front) > 100:
            self.get_logger().info(f'Препятствие впереди! {len(front)} точек')
            self.analyze_gaps(front)
        else:
            self.get_logger().info('Путь свободен')
    
    def analyze_gaps(self, points):
        # Проверяем проходы
        up    = points[points[:, 2] < -0.3]   # выше дрона
        down  = points[points[:, 2] > 0.3]    # ниже дрона
        left  = points[points[:, 1] > 0.3]    # слева
        right = points[points[:, 1] < -0.3]   # справа
        
        self.get_logger().info(
            f'Точек: вверх={len(up)} вниз={len(down)} '
            f'влево={len(left)} вправо={len(right)}'
        )
        
        # Выбираем направление с наименьшим числом препятствий
        gaps = {'up': len(up), 'down': len(down), 
                'left': len(left), 'right': len(right)}
        best = min(gaps, key=gaps.get)
        self.get_logger().info(f'Лучший проход: {best}')

def main():
    rclpy.init()
    node = GapDetector()
    rclpy.spin(node)

main()
